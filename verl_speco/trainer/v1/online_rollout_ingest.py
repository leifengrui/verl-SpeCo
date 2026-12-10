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
"""Read verified 336 rollout windows from CPU shared memory."""

import logging
import os
import re
from collections import Counter
from pathlib import Path

import ray
import torch

from verl_speco.trainer.scheduler.schedule_types import DrafterCollectionSource
from verl_speco.trainer.v1.rollout_hidden_memory import read_window
from verl_speco.trainer.v1.rollout_hidden_sample import (
    CAPTURE_DIR_ENV,
    SESSION_KEY,
    SESSION_RE,
    WINDOWS_PER_SESSION,
    verified_sample,
)


logger = logging.getLogger(__name__)


def discard_expired_windows(root, min_revision):
    """Reclaim only this run's expired capture files and empty directories."""
    if not root.is_dir():
        return
    for directory in root.iterdir():
        if (
            not directory.name.isascii()
            or not directory.name.isdigit()
            or int(directory.name) >= min_revision
            or not directory.is_dir()
            or directory.is_symlink()
        ):
            continue
        for session in directory.iterdir():
            if (
                not SESSION_RE.fullmatch(session.name)
                or not session.is_dir()
                or session.is_symlink()
            ):
                continue
            try:
                for path in session.iterdir():
                    if (
                        path.suffix in {".shm", ".tmp"}
                        and re.fullmatch(r"[0-9a-f]{32}", path.stem)
                        and path.is_file()
                        and not path.is_symlink()
                    ):
                        path.unlink(missing_ok=True)
                session.rmdir()
            except OSError as error:
                logger.debug(
                    "Deferred rollout spool cleanup for %s: %s", session, error
                )
        try:
            directory.rmdir()
        except OSError:
            pass


def _retained_windows_by_owner(replies, owners):
    counts = [[] for _ in range(owners)]
    for reply in replies:
        if reply is not None:
            owner, count = reply
            if not 0 <= owner < owners or count < 0:
                raise RuntimeError(f"Invalid rollout window quota reply: {reply!r}")
            counts[owner].append(count)
    if not all(counts):
        raise RuntimeError(
            f"Missing rollout window quota reply for a drafter replica: {counts}"
        )
    # All SP ranks normally report the same pool. Use the largest count
    # so a divergent rank cannot exceed its memory quota during top-up.
    return [max(replica_counts) for replica_counts in counts]


def collect_rollout_hidden(trainer, batch, metrics):
    plan = trainer._speco_plan_drafter_collection(DrafterCollectionSource.ROLLOUT)
    metrics.update(plan.metrics())
    trainer._speco_last_collected_samples = 0
    trainer._speco_last_collected_step = None
    if not plan.collect:
        return

    step = int(trainer.global_steps)
    root = Path(os.environ[CAPTURE_DIR_ENV])
    training = trainer._speco_drafter_training_config()
    history = int(training.get("sample_last_n_steps", 4))
    min_version = max(1, step - history)
    discard_expired_windows(root, min_version - 1)
    revision_dirs = [root / str(rev) for rev in range(step - 1, min_version - 2, -1)]
    quota = 10
    if (
        int(training["training_interval_steps"]) != 2
        or history != 1
        or not training["use_data_buffer"]
        or int(training["batch_size_per_gpu"]) > quota
    ):
        raise RuntimeError(
            "Rollout window quota requires a two-step cached drafter update"
        )
    owners = int(trainer._speco_owner_bucket_count() or 1)
    if step % 2:
        trainer._speco_set_drafter_global_step()
        retained = [0] * owners
    else:
        replies = trainer._ray_get_if_needed(
            trainer._require_speco_worker_group().set_global_step(
                step, report_rollout_windows=True
            )
        )
        retained = _retained_windows_by_owner(replies, owners)
    room = [max(quota - count, 0) for count in retained]
    metrics["drafter/rollout_hidden_update_cap_per_replica"] = quota
    for owner, count in enumerate(retained):
        metrics[f"drafter/rollout_hidden_retained_owner_{owner}"] = count
    if not any(room) or not any(path.is_dir() for path in revision_dirs):
        metrics["drafter/rollout_hidden_collected"] = 0
        return
    _, padded = trainer._speco_v1_batch_data(batch)
    sessions = padded.non_tensor_batch.get(SESSION_KEY, [])
    prompt_width = padded.batch["prompts"].size(1)
    window = trainer._speco_oldlogprob_window_train_rows(training)
    sample_limit = min(
        len(sessions) * WINDOWS_PER_SESSION,
        int(training["dspark_collect_samples_per_step"]),
    )
    sample_limit = min(sample_limit, sum(room))
    max_samples = plan.max_samples_per_replica
    max_tokens = plan.max_tokens_per_replica
    width = 5120
    # Try one valid window from each trajectory before admitting a second.
    by_slot: list[list[tuple]] = [[] for _ in range(WINDOWS_PER_SESSION)]
    visited = set()
    checked_sessions = set()
    reject_reasons = Counter()
    spool_sessions = 0
    for i, session in enumerate(sessions):
        if (
            not isinstance(session, str)
            or not SESSION_RE.fullmatch(session)
            or session in checked_sessions
        ):
            continue
        checked_sessions.add(session)
        row_mask = padded.batch["attention_mask"][i].bool()
        ids = padded.batch["input_ids"][i][row_mask].cpu()
        response_mask = (
            padded.batch["response_mask"][i][row_mask[prompt_width:]].bool().cpu()
        )
        mask = torch.cat(
            (
                torch.zeros(ids.numel() - response_mask.numel(), dtype=torch.bool),
                response_mask,
            )
        )
        candidates = [
            path
            for directory in revision_dirs
            for path in sorted((directory / session).glob("*.shm"))
        ]
        spool_sessions += bool(candidates)
        spans = []
        for path in candidates:
            try:
                data = read_window(path)
                try:
                    item, reason = verified_sample(
                        data,
                        ids,
                        mask,
                        session=session,
                        step=step,
                        rows=window,
                        width=width,
                        min_version=min_version,
                    )
                    if item is not None:
                        window_start = data["start_position"]
                finally:
                    del data
            except (OSError, RuntimeError, ValueError):
                reject_reasons["read_error"] += 1
                logger.exception("Could not read rollout hidden window %s", path)
                continue
            if item is None:
                reject_reasons[reason] += 1
                continue
            # Keep the selection metadata only. Hidden remains in the spool.
            del item["hidden_states"]
            # Shared prefixes are fine. Deduplicate overlapping supervision
            # from retries by using the sampled response interval.
            start = int(item["_speco_global_sample_id"].rsplit(":", 2)[-2])
            first_active = int(item["speco_window_loss_mask"][0].nonzero()[0])
            span = start + first_active, start + item["input_ids"].numel()
            if any(span[0] < last and first < span[1] for first, last in spans):
                reject_reasons["overlap"] += 1
                continue
            by_slot[len(spans)].append((path, item, start - window_start))
            spans.append(span)
            if len(spans) == WINDOWS_PER_SESSION:
                break
        if spans:
            visited.add(session)

    # Rotate the second step's first owner so both steps together stay balanced.
    # A partial commit gives no trustworthy offset and leaves the default of zero.
    previous_step, next_owner = getattr(
        trainer, "_speco_rollout_owner_cursor", (None, 0)
    )
    first_owner = next_owner if step % 2 == 0 and previous_step == step - 1 else 0
    samples, paths, bucket = [], [], []
    admitted_sessions = Counter()
    admitted_starts = []
    counts = [0] * owners
    tokens = [0] * owners
    candidates = [entry for group in by_slot for entry in group]
    for path, item, hidden_start in candidates:
        if len(samples) >= sample_limit:
            break
        length = item["input_ids"].numel()
        eligible = [
            owner
            for owner in range(owners)
            if counts[owner] < room[owner]
            and (max_samples is None or counts[owner] < max_samples)
            and (max_tokens is None or tokens[owner] + length <= max_tokens)
        ]
        if not eligible:
            reject_reasons["owner_budget"] += 1
            continue
        routing = min(
            eligible,
            key=lambda owner: (
                retained[owner] + counts[owner],
                (owner - first_owner) % owners,
            ),
        )
        item["source_replica_rank"] = routing
        item["replica_rank"] = routing
        # Spool files are immutable after the writer publishes them by rename.
        hidden = read_window(path)["hidden_states"][
            :, hidden_start : hidden_start + length - 1
        ]
        item["hidden_states_ref"] = ray.put(
            hidden.transpose(0, 1).reshape(1, length - 1, -1)
        )
        del hidden
        counts[routing] += 1
        tokens[routing] += length
        samples.append(item)
        admitted_sessions[path.parent.name] += 1
        admitted_starts.append(int(item["_speco_global_sample_id"].rsplit(":", 2)[-2]))
        paths.append(path)
        bucket.append(routing)
    metrics["drafter/rollout_hidden_collected"] = 0
    metrics["drafter/rollout_hidden_candidates"] = len(candidates)
    metrics["drafter/rollout_hidden_distinct_sessions"] = len(visited)
    metrics["drafter/rollout_hidden_spool_sessions"] = spool_sessions
    logger.warning(
        "SPECO prefix ingest step=%d eligible_sessions=%d spool_sessions=%d verified=%d admitted=%s reject=%s",
        step,
        len(checked_sessions),
        spool_sessions,
        len(candidates),
        counts,
        dict(reject_reasons),
    )
    if not samples:
        return
    metrics["drafter/rollout_hidden_two_window_candidates"] = len(by_slot[1])
    metrics["drafter/rollout_hidden_two_window_admitted"] = sum(
        count == 2 for count in admitted_sessions.values()
    )
    metrics["drafter/rollout_hidden_overlap_rejected"] = reject_reasons["overlap"]
    for version, count in Counter(item["target_version"] for item in samples).items():
        metrics[f"drafter/rollout_hidden_target_version_{version}"] = count

    payload = trainer._speco_get_drafter_scheduler().prepare_collection_payload(
        source=DrafterCollectionSource.ROLLOUT,
        samples=samples,
        owners=bucket,
        owner_count=owners,
        dispatch_bucket_count=trainer._speco_dispatch_bucket_count(),
        raw_samples=len(samples),
        collection_id=plan.collection_id,
    )
    outcome = trainer._speco_execute_collection(plan, payload)
    trainer._speco_last_collected_samples = outcome.collected_samples
    trainer._speco_last_collected_step = step if outcome.collected_samples else None
    metrics.update(outcome.metrics())
    metrics["drafter/rollout_hidden_collected"] = outcome.collected_samples
    logger.info(
        "SPECO_GREEN_WINDOWS step=%d last_n=%d verified=%d admitted=%d collected=%d "
        "two_window_candidates=%d two_window_admitted=%d overlap_rejected=%d "
        "start_range=%s target_versions=%s",
        step,
        history,
        len(candidates),
        len(samples),
        outcome.collected_samples,
        len(by_slot[1]),
        sum(count == 2 for count in admitted_sessions.values()),
        reject_reasons["overlap"],
        (min(admitted_starts), max(admitted_starts)),
        dict(Counter(item["target_version"] for item in samples)),
    )
    if outcome.collected_samples == len(paths):
        trainer._speco_rollout_owner_cursor = step, (first_owner + len(paths)) % owners
        counts = Counter(bucket)
        for owner in range(owners):
            metrics[f"drafter/rollout_hidden_collected_owner_{owner}"] = counts[owner]
        for path in paths:
            path.unlink(missing_ok=True)
