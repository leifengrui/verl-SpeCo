import pytest


torch = pytest.importorskip("torch")

from verl_speco.trainer.v1.rollout_hidden_sample import token_digest, verified_sample  # noqa: E402


@pytest.mark.parametrize(
    "prompt,start,expected", [(4, 0, 4), (2100, 52, 2048), (2100, 53, None)]
)
def test_prefix_length_uses_observed_sequence_and_requires_complete_context(
    prompt, start, expected
):
    ids = torch.arange(prompt + 17)
    mask = torch.arange(ids.numel()) >= prompt
    inputs = ids[start:-1]
    labels = ids[start + 1 :].clone()
    labels[: prompt - start] = -1
    payload = {
        "session": "session",
        "target_revision": 0,
        "start_position": start,
        "prompt_length": prompt,
        "prompt_digest": token_digest(ids[:prompt]),
        "input_ids": inputs,
        "next_token_ids": labels,
        "present": torch.ones_like(inputs, dtype=torch.bool),
        "hidden_states": torch.zeros(6, inputs.numel(), 2, dtype=torch.bfloat16),
    }
    options = {
        "session": "session",
        "step": 1,
        "rows": 2144,
        "width": 2,
        "min_version": 1,
    }
    sample, reason = verified_sample(payload, ids, mask, **options)
    if expected is None:
        assert sample is None and reason == "no_complete_block_or_prefix"
        return
    assert reason is None
    assert int(sample["speco_window_loss_mask"][0].nonzero()[0]) == expected
    mask[-2] = False
    assert verified_sample(payload, ids, mask, **options)[0] is None


@pytest.mark.parametrize(
    "response_rows,expected", [(16, 0), (17, 1), (32, 4), (96, 4), (512, 4)]
)
def test_anchor_gap_relaxes_for_short_responses_and_spares_full_blocks(
    response_rows, expected
):
    from types import SimpleNamespace

    from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel

    sampler = SimpleNamespace(block_size=16, num_anchors=4, min_anchor_gap=16)
    mask = torch.tensor([[False] * 3 + [True] * response_rows])
    indices, keep = DSparkTrainingModel._sample_window_anchors(
        sampler, mask.shape[1] - 1, mask[:, :-1], mask[:, 1:]
    )
    anchors = indices[keep]
    assert anchors.numel() == expected
    for anchor in anchors.tolist():
        assert mask[0, anchor : anchor + 17].all()
    if response_rows == 32:
        assert (anchors.diff() < 16).any()
    if response_rows >= 96:
        assert (anchors.diff() >= 16).all()
