"""Bounded MRV2 capture of real prefill and verifier Hidden rows."""

import logging
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from uuid import uuid4

from verl_speco.trainer.v1.rollout_hidden_buffers import Window, WindowExporter
from verl_speco.trainer.v1.rollout_hidden_memory import write_window
from verl_speco.trainer.v1.rollout_hidden_sample import (
    BLOCK_ROWS,
    CAPTURE_DIR_ENV,
    MAX_WINDOW_ROWS,
    PREFIX_ROWS,
    REQUEST_KEY,
    RESPONSE_ROWS,
    ROLLOUT_HIDDEN_LAYERS,
    SESSION_RE,
    WINDOWS_PER_SESSION,
    token_digest,
)

logger = logging.getLogger(__name__)
SLOT_COUNT = 4
MAX_STAGING_ROWS = 2 * (MAX_WINDOW_ROWS + 8)


class PrefixWindow(Window):
    def add_prefill(self, start, tokens, layers):
        first = max(start, self.start)
        last = min(start + tokens.numel(), self.start + self.rows)
        if last <= first:
            return
        target = slice(first - self.start, last - self.start)
        source = slice(first - start, last - start)
        self.token_ids[target].copy_(tokens[source])
        self.next_ids[target].fill_(-1)
        self.present[target].fill_(True)
        for dest, values in zip(self.hidden.unbind(0), layers, strict=True):
            dest[target].copy_(values[source])


class PrefixExporter(WindowExporter):
    def _finish(self, path, metadata):
        try:
            with self.device_module.device(self.device):
                self.copy_done.synchronize()
        except Exception:
            # Keep the source alive until the runtime can confirm it is safe.
            self.failed = True
            logger.exception("SPECO prefix window D2H synchronization failed")
            return
        self._inflight_window = None
        missing = (~self.host["present"]).nonzero().flatten()
        count = int(missing[0]) if missing.numel() else self.host["present"].numel()
        start = metadata["start_position"]
        earliest_anchor = max(
            metadata["prompt_length"], start + (PREFIX_ROWS if start else 0)
        )
        if count < earliest_anchor - start + BLOCK_ROWS:
            return
        payload = {
            name: value[:, :count].contiguous()
            if name == "hidden_states"
            else value[:count]
            for name, value in self.host.items()
        }
        try:
            write_window(path, metadata, payload)
        except (OSError, RuntimeError, ValueError):
            logger.exception("SPECO prefix window write failed")


@dataclass
class Slot:
    request_id: str | None = None
    window: PrefixWindow | None = None
    exporter: PrefixExporter | None = None
    pending: tuple | None = None
    draft_revision: int = 0

    def clear(self):
        self.request_id = self.window = None


class RolloutCollector:
    expected_layers = ROLLOUT_HIDDEN_LAYERS

    def __init__(self, runner):
        from vllm.distributed import get_tensor_model_parallel_rank

        self.rank = get_tensor_model_parallel_rank()
        self.done = self.rank != 0
        self.directory = Path(os.environ[CAPTURE_DIR_ENV])
        self.hidden_size = runner.model_config.get_hidden_size()
        self.capacity = runner.num_speculative_steps + 1
        if any(
            getattr(runner, name, None) is not None
            for name in ("pcp_manager", "pp_handler", "adaptive_verification")
        ):
            raise ValueError("Rollout window capture requires TP-only MRV2")
        self.interval = int(os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL", 1))
        self.max_windows = int(
            os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS", 20)
        )
        self.rows = int(
            os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS", MAX_WINDOW_ROWS)
        )
        if self.rows != MAX_WINDOW_ROWS or min(self.interval, self.max_windows) < 1:
            raise ValueError("Invalid SPECO prefix window capture settings")
        self.metadata = {}
        self.completed = Counter()
        self.stats = Counter()
        self.submitted_requests = set()
        self.revision = -1
        self.slots = [Slot() for _ in range(SLOT_COUNT)]
        self.last_observed = None

    def register(self, request):
        record = (getattr(request.sampling_params, "extra_args", None) or {}).get(
            REQUEST_KEY
        )
        tokens = request.prompt_token_ids
        if not record or not tokens or request.mm_features:
            return
        session, revision = record
        if (
            not isinstance(session, str)
            or not SESSION_RE.fullmatch(session)
            or type(revision) is not int
            or revision < self.revision
        ):
            return
        if revision > self.revision:
            for slot in self.slots:
                slot.clear()
            self.metadata.clear()
            self.completed.clear()
            self.stats.clear()
            self.submitted_requests.clear()
            self.revision = revision
        if self.completed[session] < WINDOWS_PER_SESSION:
            self.metadata[request.req_id] = (
                session,
                revision,
                len(tokens),
                token_digest(tokens),
            )

    def _poll(self):
        for slot in self.slots:
            if slot.pending is None or slot.exporter.busy:
                continue
            path, session, revision = slot.pending
            if revision == self.revision:
                if path.is_file():
                    self.completed[session] += 1
                    self.stats["exported"] += 1
                else:
                    self.stats["incomplete_or_write_failed"] += 1
            slot.pending = None

    def forget(self, req_id):
        for slot in self.slots:
            if slot.request_id == req_id:
                self._submit(slot)
                break
        self.metadata.pop(req_id, None)
        self.submitted_requests.discard(req_id)

    def _submit(self, slot):
        req_id, window = slot.request_id, slot.window
        session, revision, prompt, digest = self.metadata[req_id]
        slot.clear()
        self.submitted_requests.add(req_id)
        path = self.directory / str(revision) / session / f"{uuid4().hex}.shm"
        metadata = {
            "request_id": req_id,
            "session": session,
            "target_revision": revision,
            "draft_revision": slot.draft_revision,
            "start_position": window.start,
            "prompt_length": prompt,
            "prompt_digest": digest,
        }
        if (
            slot.exporter is None
            or slot.exporter.host["present"].numel() != window.rows
        ):
            slot.exporter = PrefixExporter(window)
        if slot.exporter.publish(window, path, metadata) is not None:
            slot.pending = path, session, revision
        else:
            self.stats["export_unavailable"] += 1

    def _staged_rows(self):
        total = 0
        for slot in self.slots:
            window = slot.window
            inflight = getattr(slot.exporter, "_inflight_window", None)
            for live in (window, inflight):
                if live is not None:
                    total += live.rows + live.capacity
        return total

    def run(
        self, batch, final, aux, sampled_ids, num_sampled, num_rejected, draft_revision
    ):
        if draft_revision and batch.num_draft_tokens:
            observed = next(
                (
                    (self.metadata[key][1], draft_revision)
                    for key in batch.req_ids
                    if key in self.metadata
                ),
                None,
            )
            if observed is not None and observed != self.last_observed:
                logger.warning(
                    "Online rollout verify target_revision=%d draft_revision=%d",
                    *observed,
                )
                self.last_observed = observed
        if self.revision < 0 or (self.revision + 1) % self.interval:
            return
        self._poll()
        active = {
            slot.request_id: slot for slot in self.slots if slot.request_id is not None
        }
        occupied = self.completed.copy()
        for req_id in active:
            occupied[self.metadata[req_id][0]] += 1
        for slot in self.slots:
            if slot.pending is not None and slot.pending[2] == self.revision:
                occupied[slot.pending[1]] += 1
        eligible = [i for i, req in enumerate(batch.req_ids) if req in self.metadata]
        eligible.sort(
            key=lambda i: (
                batch.req_ids[i] not in active,
                occupied[self.metadata[batch.req_ids[i]][0]],
                i,
            )
        )
        layers = (*aux, final) if aux is not None else (final,)
        if len(layers) != self.expected_layers:
            self.stats["hidden_layout_unavailable"] += len(eligible)
            return

        for i in eligible:
            req_id = batch.req_ids[i]
            session, _, prompt, _ = self.metadata[req_id]
            slot = active.get(req_id)
            lo, hi = map(int, batch.query_start_loc_np[i : i + 2])
            count = hi - lo
            if count <= 0:
                continue
            computed = int(batch.num_computed_tokens_np[i])
            prefilling = bool(batch.is_prefilling_np[i])
            if not prefilling and count > min(self.capacity, sampled_ids.shape[-1]):
                continue
            if slot is not None and slot.draft_revision != draft_revision:
                slot.clear()
                self.stats["revision_changed"] += 1
                continue
            if slot is not None and computed >= slot.window.start + slot.window.rows:
                self._submit(slot)
                continue
            if slot is None:
                if (
                    req_id in self.submitted_requests
                    or occupied[session] >= WINDOWS_PER_SESSION
                    or occupied.total() >= self.max_windows
                ):
                    continue
                start = max(0, prompt - PREFIX_ROWS, computed)
                if computed + count <= start:
                    continue
                earliest_anchor = max(prompt, start + (PREFIX_ROWS if start else 0))
                rows = earliest_anchor + RESPONSE_ROWS - start
                slot = next(
                    (
                        item
                        for item in self.slots
                        if item.window is None
                        and item.pending is None
                        and not getattr(item.exporter, "failed", False)
                    ),
                    None,
                )
                if (
                    slot is None
                    or self._staged_rows() + rows + self.capacity > MAX_STAGING_ROWS
                ):
                    self.stats["slot_or_budget_busy"] += 1
                    continue
                self.check_layout(layers, batch.num_tokens)
                slot.window = PrefixWindow(
                    start, rows, self.capacity, layers, batch.input_ids, sampled_ids
                )
                slot.request_id = req_id
                slot.draft_revision = draft_revision
                active[req_id] = slot
                occupied[session] += 1
                self.stats["started"] += 1

            tokens = batch.input_ids[lo:hi]
            values = tuple(layer[lo:hi] for layer in layers)
            if prefilling:
                slot.window.add_prefill(computed, tokens, values)
            else:
                slot.window.add(
                    batch.positions[lo:hi],
                    num_sampled[i],
                    num_rejected[i],
                    tokens,
                    sampled_ids[i, :count],
                    values,
                )

    def check_layout(self, layers, num_tokens):
        if any(
            layer.ndim != 2
            or layer.shape[0] < num_tokens
            or layer.shape[1] != self.hidden_size
            or layer.device != layers[0].device
            or layer.dtype != layers[0].dtype
            for layer in layers
        ):
            raise ValueError("Rollout windows require aligned full-width hidden layers")

    def drain(self):
        for slot in self.slots:
            if slot.window is not None:
                self._submit(slot)
        deadline = monotonic() + 30
        for slot in self.slots:
            exporter = slot.exporter
            if exporter is None:
                continue
            if exporter.writer is not None:
                exporter.writer.join(timeout=max(0, deadline - monotonic()))
            if exporter.busy or exporter._inflight_window is not None:
                raise RuntimeError(
                    "SPECO prefix window export has not drained before rollout sleep"
                )
        self._poll()
        logger.warning(
            "SPECO prefix capture revision=%d counts=%s",
            self.revision,
            dict(self.stats),
        )


def call(runner, method, *args):
    state = getattr(runner, "_speco_online_rollout_collector", None)
    if state is False or (state is not None and state.done):
        return
    if state is None and method != "register":
        return
    try:
        if state is None:
            state = RolloutCollector(runner)
            runner._speco_online_rollout_collector = state
        if not state.done:
            getattr(state, method)(*args)
    except Exception:
        logger.exception("SPECO prefix capture method %s failed", method)
        if state is not None:
            state.drain()
        runner._speco_online_rollout_collector = False
