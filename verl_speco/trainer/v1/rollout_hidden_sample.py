"""Convert revision-tagged rollout windows into existing DSpark collection samples."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import torch


CAPTURE_DIR_ENV = "SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"
REQUEST_KEY = "speco_online_rollout_hidden"
SESSION_KEY = "_speco_rollout_hidden_session"
SESSION_RE = re.compile(r"session-sample-[0-9]+-rollout-[0-9]+-[0-9a-f]{32}\Z")


def token_digest(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<u4").tobytes()).hexdigest()


def verified_sample(
    payload, ids, loss_mask, *, session, step, rows, width, min_version
):
    """Return a legacy DSpark payload only for a window in this committed trajectory."""
    if payload.get("session") != session:
        return None
    rev = payload.get("target_revision")
    if type(rev) is not int or not min_version <= rev + 1 <= step:
        return None
    # Colocate-async publishes Actor step v after its update. The legacy
    # history cache labels the same head by the next step's pre-update index.
    target_version = rev + 1
    start, prompt = payload.get("start_position"), payload.get("prompt_length")
    if type(start) is not int or type(prompt) is not int or not 0 < prompt <= start:
        return None
    if start + rows >= ids.numel() or token_digest(ids[:prompt]) != payload.get(
        "prompt_digest"
    ):
        return None

    inputs, labels = payload.get("input_ids"), payload.get("next_token_ids")
    hidden, present = payload.get("hidden_states"), payload.get("present")
    if not all(torch.is_tensor(value) for value in (inputs, labels, hidden, present)):
        return None
    tokens = ids[start : start + rows + 1]
    if (
        inputs.shape != (rows,)
        or labels.shape != (rows,)
        or not torch.equal(inputs, tokens[:-1])
        or not torch.equal(labels, tokens[1:])
        or not bool(loss_mask[start : start + rows + 1].all())
        or present.shape != (rows,)
        or not bool(present.all())
        or hidden.shape != (9, rows, width)
        or hidden.dtype != torch.bfloat16
        or not bool(torch.isfinite(hidden).all())
    ):
        return None

    return {
        "input_ids": tokens.unsqueeze(0),
        # The commit RPC requires both keys. This verified window contains
        # only response tokens, and the trainer treats None as all valid rows.
        "prompts": None,
        "responses": None,
        "hidden_states_layout": "dflash_aux_plus_last",
        "hidden_position_start": 0,
        "hidden_position_end": rows,
        "hidden_positions": torch.arange(rows).unsqueeze(0),
        "hidden_states": hidden.transpose(0, 1).reshape(1, rows, 9 * width),
        "global_step": step,
        "target_version": target_version,
        "_speco_global_sample_id": f"rollout:{session}:{start}:{rev}",
    }
