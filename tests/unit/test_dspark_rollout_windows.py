# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.integration import rollout_window_capture as capture
from verl_speco.trainer.v1 import online_rollout_ingest as ingest
from verl_speco.trainer.v1 import rollout_hidden_memory as memory
from verl_speco.trainer.v1 import rollout_hidden_sample as sample
from verl_speco.trainer.v1.online_rollout_ingest import _retained_windows_by_owner


class SyncExporter(capture.PrefixExporter):
    def __init__(self, window):
        self.host = {key: value.clone() for key, value in window.payload().items()}
        self.device_module = SimpleNamespace(device=lambda _: nullcontext())
        self.copy_done = SimpleNamespace(synchronize=lambda: None)
        self.device = "cpu"
        self.writer = None
        self.failed = False
        self._inflight_window = None

    def publish(self, window, path, metadata):
        self.host = {key: value.clone() for key, value in window.payload().items()}
        self._finish(path, metadata)
        return True


def batch_for(requests, sources, computed, prefill):
    offsets = [0]
    for source in sources:
        offsets.append(offsets[-1] + len(source))
    tokens = torch.cat(sources)
    return SimpleNamespace(
        req_ids=requests,
        query_start_loc_np=offsets,
        num_computed_tokens_np=computed,
        is_prefilling_np=prefill,
        positions=torch.cat(
            [torch.arange(c, c + len(ids)) for c, ids in zip(computed, sources)]
        ),
        input_ids=tokens,
        num_tokens=len(tokens),
        num_draft_tokens=0,
    )


def run(collector, batch, labels):
    values = batch.input_ids[:, None].repeat(1, 2).to(torch.bfloat16)
    collector.run(
        batch,
        values,
        (values,) * 5,
        labels,
        torch.full((len(batch.req_ids),), labels.shape[1]),
        torch.zeros(len(batch.req_ids), dtype=torch.long),
        0,
    )


def request(key, prefix, slot):
    return SimpleNamespace(
        req_id=key,
        prompt_token_ids=prefix.tolist(),
        mm_features=None,
        sampling_params=SimpleNamespace(extra_args={sample.REQUEST_KEY: (slot, 0)}),
    )


def test_capture_and_verify(tmp_path, monkeypatch):
    root = tmp_path
    monkeypatch.setenv(sample.CAPTURE_DIR_ENV, str(root))
    monkeypatch.setattr(capture, "PrefixExporter", SyncExporter)

    def init_capture(self, runner, directory):
        self.rank = 0
        self.directory = Path(directory)
        self.capacity = 8
        self.hidden_size = 2

    monkeypatch.setattr(capture.Probe, "__init__", init_capture)
    collector = capture.RolloutCollector(None)
    sessions = [f"session-sample-{i}-rollout-0-{'a' * 32}" for i in range(4)]
    key = [f"id-{i}" for i in range(4)]
    ids = [torch.arange(1, 3 + 26) + i for i in range(4)]
    for k, seq, s in zip(key, ids, sessions, strict=True):
        collector.register(request(k, seq[:3], s))
    run(
        collector,
        batch_for(key, [seq[:3] for seq in ids], [0] * 4, [True] * 4),
        torch.zeros(4, 1, dtype=torch.long),
    )
    assert sum(slot.window is not None for slot in collector.slots) == 4
    for pos in (3, 11, 19):
        run(
            collector,
            batch_for(key, [seq[pos : pos + 8] for seq in ids], [pos] * 4, [False] * 4),
            torch.stack([seq[pos + 1 : pos + 9] for seq in ids]),
        )
    collector.drain()
    assert collector.stats["exported"] == 4 and collector._staged_rows() == 0
    for s, seq in zip(sessions, ids, strict=True):
        (path,) = (root / "0" / s).glob("*.shm")
        payload = memory.read_window(path)
        mask = torch.arange(seq.numel()) >= 3
        row, reason = sample.verified_sample(
            payload, seq, mask, session=s, step=1, rows=2144, width=2, min_version=1
        )
        assert reason is None
        assert row["input_ids"].equal(seq.unsqueeze(0))
        assert row["speco_window_loss_mask"].equal(mask.unsqueeze(0))
        assert row["hidden_states"].shape == (6, 27, 2)
        assert row["target_version"] == 1
        partial_mask = mask.clone()
        partial_mask[15] = False
        assert (
            sample.verified_sample(
                payload,
                seq,
                partial_mask,
                session=s,
                step=1,
                rows=2144,
                width=2,
                min_version=1,
            )[0]
            is None
        )
        bad = {**payload, "next_token_ids": payload["next_token_ids"].clone()}
        bad["next_token_ids"][8] = -1
        assert (
            sample.verified_sample(
                bad, seq, mask, session=s, step=1, rows=2144, width=2, min_version=1
            )[1]
            == "next_token_ids"
        )

    long_collector = capture.RolloutCollector(None)
    prefixes = [torch.arange(2500)] * 4
    for k, seq, s in zip(key, prefixes, sessions, strict=True):
        long_collector.register(request(k, seq, s))
    run(
        long_collector,
        batch_for(key, [seq[450:460] for seq in prefixes], [450] * 4, [True] * 4),
        torch.zeros(4, 1, dtype=torch.long),
    )
    assert sum(slot.window is not None for slot in long_collector.slots) == 2
    assert long_collector._staged_rows() == capture.MAX_STAGING_ROWS
    assert long_collector.stats["slot_or_budget_busy"] == 2


def test_full_prefix():
    s = f"session-sample-0-rollout-0-{'a' * 32}"
    ids = torch.arange(2100 + 17)
    mask = torch.arange(len(ids)) >= 2100
    payload = {
        "session": s,
        "target_revision": 0,
        "prompt_length": 2100,
        "prompt_digest": sample.token_digest(ids[:2100]),
    }
    for start in (52, 53):
        row_ids = ids[start:-1]
        next_ids = ids[start + 1 :].clone()
        next_ids[: 2100 - start] = -1
        result, reason = sample.verified_sample(
            {
                **payload,
                "start_position": start,
                "input_ids": row_ids,
                "next_token_ids": next_ids,
                "hidden_states": torch.zeros(6, len(row_ids), 2, dtype=torch.bfloat16),
                "present": torch.ones(len(row_ids), dtype=torch.bool),
            },
            ids,
            mask,
            session=s,
            step=1,
            rows=2144,
            width=2,
            min_version=1,
        )
        if start == 52:
            assert (
                reason is None
                and result["speco_window_loss_mask"][0].nonzero()[0].item() == 2048
            )
        else:
            assert result is None and reason == "no_complete_block_or_prefix"


def test_window_anchors_relax_only_for_short_responses():
    instance = SimpleNamespace(num_anchors=4, block_size=16, min_anchor_gap=16)
    for length in (17, 20, 80, 512):
        mask = torch.tensor([[0] * 3 + [1] * length])
        context, next_mask = mask[:, :-1], mask[:, 1:]
        anchors, keep = DSparkTrainingModel._sample_window_anchors(
            instance, context.shape[1], context, next_mask
        )
        valid = anchors[keep].tolist()
        assert len(valid) == (1 if length == 17 else 4)
        assert all(context[0, a] and next_mask[0, a : a + 16].all() for a in valid)
        if length == 20:
            assert valid == [3, 4, 5, 6]
        elif length >= 80:
            assert all(b - a >= 16 for a, b in zip(valid, valid[1:]))


def test_retained_counts_use_largest_rank_per_replica():
    assert _retained_windows_by_owner([(0, 4), (0, 6), (1, 3), None], 2) == [6, 3]
    with pytest.raises(RuntimeError, match="Missing rollout window quota reply"):
        _retained_windows_by_owner([(0, 1)], 2)


def test_second_step_fills_replica_deficits_before_ray_put(tmp_path, monkeypatch):
    monkeypatch.setenv(sample.CAPTURE_DIR_ENV, str(tmp_path))
    ids = torch.arange(20)
    sessions = [f"session-sample-{i}-rollout-0-{'a' * 32}" for i in range(4)]
    for session in sessions:
        memory.write_window(
            tmp_path / "1" / session / ("b" * 32 + ".shm"),
            dict(
                session=session,
                target_revision=1,
                start_position=0,
                prompt_length=3,
                prompt_digest=sample.token_digest(ids[:3]),
            ),
            dict(
                input_ids=ids[:-1],
                next_token_ids=ids[1:],
                present=torch.ones(19, dtype=torch.bool),
                hidden_states=torch.zeros(6, 19, 5120, dtype=torch.bfloat16),
            ),
        )
    room = [(0, 9), (0, 8), (1, 8)]
    workers = SimpleNamespace(set_global_step=lambda step, **kw: room)
    tensors = {
        "prompts": ids[:3].repeat(4, 1),
        "attention_mask": torch.ones(4, 20, dtype=torch.bool),
        "input_ids": ids.repeat(4, 1),
        "response_mask": torch.ones(4, 17, dtype=torch.bool),
    }
    padded = SimpleNamespace(
        batch=tensors, non_tensor_batch={sample.SESSION_KEY: sessions}
    )
    plan = SimpleNamespace(
        collect=True,
        metrics=dict,
        max_samples_per_replica=None,
        max_tokens_per_replica=None,
        collection_id="step2",
    )
    admitted = []
    scheduler = SimpleNamespace(
        prepare_collection_payload=lambda **items: admitted.append(items) or items
    )
    trainer = SimpleNamespace(
        global_steps=2,
        _speco_plan_drafter_collection=lambda source: plan,
        _speco_owner_bucket_count=lambda: 2,
        _speco_dispatch_bucket_count=lambda: 2,
        _speco_drafter_training_config=lambda: dict(
            sample_last_n_steps=1,
            training_interval_steps=2,
            use_data_buffer=True,
            batch_size_per_gpu=8,
            rollout_window_quota_per_replica=10,
            dspark_collect_samples_per_step=50,
        ),
        _ray_get_if_needed=lambda replies: replies,
        _require_speco_worker_group=lambda: workers,
        _speco_v1_batch_data=lambda batch: (batch, padded),
        _speco_get_drafter_scheduler=lambda: scheduler,
        _speco_execute_collection=lambda plan, payload: SimpleNamespace(
            metrics=dict, collected_samples=len(payload["samples"])
        ),
    )
    sent = []
    monkeypatch.setattr(
        ingest.ray, "put", lambda tensor: sent.append(tensor.shape) or "ref"
    )
    metrics = {}
    ingest.collect_rollout_hidden(trainer, None, metrics)
    assert len(sent) == 3
    assert admitted[0]["owners"] == [1, 0, 1]
    assert [item["target_version"] for item in admitted[0]["samples"]] == [2, 2, 2]
    assert metrics["drafter/rollout_hidden_collected"] == 3
    assert len(list(tmp_path.glob("*/*/*.shm"))) == 1
