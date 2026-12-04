"""Bounded MRV2 writer for online DSpark collection."""

import logging
import os
from pathlib import Path
from uuid import uuid4

from vllm.v1.worker.gpu.speco_rollout_hidden_probe import Probe, Window, WindowExporter
from vllm.v1.worker.gpu.speco_rollout_hidden_sample import (
    CAPTURE_DIR_ENV,
    REQUEST_KEY,
    SESSION_RE,
    token_digest,
)


logger = logging.getLogger(__name__)


class RolloutCollector(Probe):
    """One staging window and one writer per TP replica."""

    def __init__(self, runner):
        super().__init__(runner, os.environ[CAPTURE_DIR_ENV])
        self.done = self.rank != 0
        self.rows = 512
        self.metadata = {}
        self.revision = -1
        self.completed_sessions = set()
        self.exporter = None
        self.pending = None
        self.window_end_possible = False
        self.draft_revision = 0
        self.last_observed = None

    def register(self, request):
        extra = getattr(request.sampling_params, "extra_args", None) or {}
        record = extra.get(REQUEST_KEY)
        tokens = request.prompt_token_ids
        if not record or not tokens or request.mm_features:
            return
        session, revision = record
        if not isinstance(session, str) or not SESSION_RE.fullmatch(session) or type(revision) is not int or revision < self.revision:
            return
        if revision > self.revision:
            self.revision = revision
            self.completed_sessions.clear()
        if session not in self.completed_sessions:
            self.metadata[request.req_id] = (session, revision, len(tokens), token_digest(tokens))

    def forget(self, req_id):
        if self.request_id == req_id:
            if self.window_end_possible:
                self.submit()
            else:
                self.request_id = self.window = None
        self.metadata.pop(req_id, None)

    def run(self, batch, final, aux, sampled_ids, num_sampled, num_rejected, draft_revision):
        if draft_revision and batch.num_draft_tokens:
            for req_id in batch.req_ids:
                record = self.metadata.get(req_id)
                if record is not None:
                    observed = (record[1], draft_revision)
                    if observed != self.last_observed:
                        logger.warning(
                            "Online rollout verify target_revision=%d draft_revision=%d",
                            *observed,
                        )
                        self.last_observed = observed
                    break
        if self.exporter is not None and (self.exporter.failed or self.exporter.busy):
            return
        if self.pending is not None:
            path, session, revision = self.pending
            if revision == self.revision and path.is_file():
                self.completed_sessions.add(session)
            self.pending = None
        if len(self.completed_sessions) >= 8:
            return
        for i, req_id in enumerate(batch.req_ids):
            if self.request_id is not None and req_id != self.request_id:
                continue
            record = self.metadata.get(req_id)
            if record is None or batch.is_prefilling_np[i]:
                continue
            session, revision, prompt_len, _ = record
            if revision != self.revision or session in self.completed_sessions:
                continue
            lo, hi = map(int, batch.query_start_loc_np[i:i + 2])
            count = hi - lo
            if not 0 < count <= min(self.capacity, sampled_ids.shape[-1]):
                continue
            computed = int(batch.num_computed_tokens_np[i])
            start = self.window.start if self.window is not None else max(
                prompt_len - 1 + self.output_offset, computed
            )
            if computed >= start + self.rows:
                if self.window is not None:
                    self.submit()
                    return
                continue
            if computed + count <= start:
                continue
            layers = (*aux, final) if aux is not None else (final,)
            if self.window is None:
                self.check_layout(layers, batch.num_tokens)
                self.window = Window(start, self.rows, self.capacity, layers, batch.input_ids, sampled_ids)
                self.request_id = req_id
                self.window_end_possible = False
                self.draft_revision = draft_revision
            if self.draft_revision != draft_revision:
                self.request_id = self.window = None
                return
            self.window.add(
                batch.positions[lo:hi], num_sampled[i], num_rejected[i],
                batch.input_ids[lo:hi], sampled_ids[i, :count],
                tuple(layer[lo:hi] for layer in layers),
            )
            self.window_end_possible |= computed + count >= start + self.rows
            return

    def submit(self):
        req_id, window = self.request_id, self.window
        self.request_id = self.window = None
        session, revision, prompt_len, digest = self.metadata[req_id]
        path = self.directory / str(revision) / session / f"{uuid4().hex}.pt"
        metadata = {
            "request_id": req_id,
            "session": session,
            "target_revision": revision,
            "draft_revision": self.draft_revision,
            "start_position": window.start,
            "prompt_length": prompt_len,
            "prompt_digest": digest,
        }
        if self.exporter is None:
            self.exporter = WindowExporter(window)
        if self.exporter.publish(window, path, metadata) is not None:
            self.pending = path, session, revision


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
        logger.exception("Disabled online rollout hidden capture on this worker")
        runner._speco_online_rollout_collector = False
