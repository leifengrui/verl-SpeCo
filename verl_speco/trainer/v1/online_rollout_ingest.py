"""SPECO V1 consumer for the bounded MRV2 rollout capture spool."""

import logging
import os
import re
from pathlib import Path

import ray
import torch

from verl_speco.trainer.scheduler.schedule_types import DrafterCollectionSource
from verl_speco.trainer.v1.rollout_hidden_sample import (
    CAPTURE_DIR_ENV,
    SESSION_KEY,
    SESSION_RE,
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
                        path.suffix in {".pt", ".tmp"}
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


def collect_rollout_hidden(trainer, batch, metrics):
    plan = trainer._speco_plan_drafter_collection(DrafterCollectionSource.ROLLOUT)
    metrics.update(plan.metrics())
    trainer._speco_last_collected_samples = 0
    trainer._speco_last_collected_step = None
    if not plan.collect:
        return

    step = int(trainer.global_steps)
    root = Path(os.environ[CAPTURE_DIR_ENV])
    history = int(
        trainer._speco_drafter_training_config().get("sample_last_n_steps", 4)
    )
    min_version = max(1, step - history)
    discard_expired_windows(root, min_version - 1)
    revision_dirs = [root / str(rev) for rev in range(step - 1, min_version - 2, -1)]
    trainer._speco_set_drafter_global_step()
    if not any(path.is_dir() for path in revision_dirs):
        metrics["drafter/rollout_hidden_collected"] = 0
        return
    _, padded = trainer._speco_v1_batch_data(batch)
    sessions = padded.non_tensor_batch.get(SESSION_KEY, [])
    owners = int(trainer._speco_owner_bucket_count() or 1)
    prompt_width = padded.batch["prompts"].size(1)
    window = trainer._speco_oldlogprob_window_train_rows(
        trainer._speco_drafter_training_config()
    )
    width = 5120
    samples, paths, bucket = [], [], []
    visited = set()
    for i, session in enumerate(sessions):
        if (
            not isinstance(session, str)
            or not SESSION_RE.fullmatch(session)
            or session in visited
        ):
            continue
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
        candidates = (
            path
            for directory in revision_dirs
            for path in sorted((directory / session).glob("*.pt"))
        )
        for path in candidates:
            try:
                data = torch.load(path, weights_only=True, map_location="cpu")
                item = verified_sample(
                    data,
                    ids,
                    mask,
                    session=session,
                    step=step,
                    rows=window,
                    width=width,
                    min_version=min_version,
                )
            except (OSError, RuntimeError, ValueError):
                logger.exception("Could not read rollout hidden window %s", path)
                continue
            if item is not None:
                routing = len(samples) % owners
                item["source_replica_rank"] = routing
                item["replica_rank"] = routing
                item["hidden_states_ref"] = ray.put(item.pop("hidden_states"))
                samples.append(item)
                paths.append(path)
                bucket.append(routing)
                visited.add(session)
                break
    metrics["drafter/rollout_hidden_collected"] = 0
    metrics["drafter/rollout_hidden_candidates"] = len(samples)
    if not samples:
        return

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
    if outcome.collected_samples == len(paths):
        for path in paths:
            path.unlink(missing_ok=True)
