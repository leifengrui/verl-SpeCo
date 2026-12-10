# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression for the Uni-Agent Ascend rollout window ingestion protocol."""

from types import SimpleNamespace

import pytest
import torch

from verl_speco.trainer.scheduler import DrafterScheduler
from verl_speco.trainer.scheduler.schedule_types import DrafterCollectionSource
from verl_speco.trainer.v1 import online_rollout_ingest as ingest
from verl_speco.trainer.v1 import rollout_window_spool as spool
from verl_speco.trainer.v1.rollout_hidden_sample import token_digest, verified_sample


def test_rolling_windows_preserve_late_positions_and_admit_one_per_session_first(
    monkeypatch, tmp_path
):
    ids = torch.arange(7001)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:4] = False
    mask[4200:4210] = False
    sessions = [f"session-sample-{i}-rollout-0-" + "a" * 32 for i in range(2)]
    payloads = {}
    for i, starts in enumerate(((0, 100, 2100), (0,))):
        for order, start in enumerate(starts):
            rows = 2144 if start else 100
            path = tmp_path / "1" / sessions[i] / f"{order:032x}.shm"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            payloads[path] = {
                "session": sessions[i],
                "target_revision": 1,
                "start_position": start,
                "prompt_length": 4,
                "prompt_digest": token_digest(ids[:4]),
                "input_ids": ids[start : start + rows].to(torch.int32),
                "next_token_ids": ids[start + 1 : start + rows + 1],
                "present": torch.ones(rows, dtype=torch.bool),
                "hidden_states": torch.arange(rows)
                .expand(6, -1)
                .unsqueeze(-1)
                .to(torch.bfloat16),
            }

    # Add a duplicate first window to exercise overlap rejection.
    duplicate = tmp_path / "1" / sessions[0] / f"{1:032x}.shm"
    payloads[duplicate] = payloads[tmp_path / "1" / sessions[0] / f"{0:032x}.shm"]
    monkeypatch.setenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR", str(tmp_path))
    monkeypatch.setattr(spool, "read_window", payloads.__getitem__)
    monkeypatch.setattr(
        spool,
        "verified_sample",
        lambda *args, **kwargs: verified_sample(*args, **{**kwargs, "width": 1}),
    )
    monkeypatch.setattr(spool.ray, "put", lambda value: value)
    batch = SimpleNamespace(
        non_tensor_batch={"_speco_rollout_hidden_session": sessions},
        batch={
            "prompts": ids[:4].repeat(2, 1),
            "input_ids": ids.repeat(2, 1),
            "attention_mask": torch.ones((2, ids.numel()), dtype=torch.bool),
            "response_mask": mask[4:].repeat(2, 1),
        },
    )
    admitted = []

    def execute(plan, payload):
        admitted.extend(payload.buckets[0])
        return SimpleNamespace(collected_samples=len(admitted), metrics=lambda: {})

    def plan(source):
        assert source is DrafterCollectionSource.ROLLOUT
        return SimpleNamespace(
            collect=True,
            max_samples_per_replica=20,
            max_tokens_per_replica=51220,
            collection_id="test",
            metrics=lambda: {},
        )

    trainer = SimpleNamespace(
        global_steps=2,
        _speco_plan_drafter_collection=plan,
        _speco_drafter_training_config=lambda: {
            "sample_last_n_steps": 1,
            "training_interval_steps": 2,
            "use_data_buffer": True,
            "batch_size_per_gpu": 8,
            "dspark_collect_samples_per_step": 80,
        },
        _speco_owner_bucket_count=lambda: 1,
        _require_speco_worker_group=lambda: SimpleNamespace(
            set_global_step=lambda step, **kwargs: [(0, 0)],
        ),
        _ray_get_if_needed=lambda result: result,
        _speco_v1_batch_data=lambda _: (None, batch),
        _speco_oldlogprob_window_train_rows=lambda _: 2144,
        _speco_get_drafter_scheduler=DrafterScheduler,
        _speco_dispatch_bucket_count=lambda: 1,
        _speco_execute_collection=execute,
    )
    metrics = {}
    ingest.collect_rollout_hidden(trainer, batch, metrics)
    identities = [item["_speco_global_sample_id"].split(":")[1] for item in admitted]
    assert identities == [sessions[0], sessions[1], sessions[0]]
    assert metrics["drafter/rollout_hidden_overlap_rejected"] == 1
    assert metrics["drafter/rollout_hidden_two_window_admitted"] == 1
    assert all(item["target_version"] == 2 for item in admitted)
    later = admitted[-1]
    assert later["input_ids"][0, 0] == 2100
    assert later["hidden_states_ref"].shape == (1, 2144, 6)
    assert later["speco_window_loss_mask"][0, 2048:2100].all()
    assert not later["speco_window_loss_mask"][0, 2100:2110].any()


@pytest.mark.parametrize("revision", [0, 3])
def test_rolling_window_rejects_versions_outside_last_n(revision):
    item, reason = verified_sample(
        {"session": "row", "target_revision": revision},
        torch.arange(3),
        torch.ones(3, dtype=torch.bool),
        session="row",
        step=3,
        rows=2144,
        width=1,
        min_version=2,
    )
    assert item is None and reason == "revision"


@pytest.mark.parametrize("actor_error", [False, True])
def test_node_local_window_validation_overlaps_oldlogprob(monkeypatch, actor_error):
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin, specopd_adapter

    events = []
    monkeypatch.setattr(specopd_adapter, "enabled", lambda _: False)

    def prefetch(trainer, batch, metrics):
        events.append("start_validation")
        yield
        events.append("commit")

    monkeypatch.setattr(ingest, "prefetch_rollout_hidden", prefetch)

    class Upstream:
        def _compute_old_log_prob(self, batch, metrics):
            events.append("actor")
            if actor_error:
                raise RuntimeError("Actor failed")
            return batch

    class Trainer(SpecoV1Mixin, Upstream):
        pass

    trainer = Trainer()
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout={
                "drafter": {
                    "training": {
                        "collect_hidden_states_from_rollout": True,
                        "rollout_hidden_node_local": True,
                    }
                },
            }
        )
    )
    batch = object()
    metrics = {}
    if actor_error:
        with pytest.raises(RuntimeError, match="Actor failed"):
            trainer._compute_old_log_prob(batch, metrics)
        assert events == ["start_validation", "actor"]
    else:
        assert trainer._compute_old_log_prob(batch, metrics) is batch
        assert events == ["start_validation", "actor", "commit"]
        assert "timing_s/green_oldlogprob_actor" in metrics
