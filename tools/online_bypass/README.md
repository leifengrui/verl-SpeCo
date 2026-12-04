# Online DSpark bypass and rollout hidden collection

This directory contains the experiment overlay for the 336 Ascend runtime. Apply it to isolated copies of the matching vLLM MRV2, veRL, Uni-Agent and SPECO package trees. The installer verifies source anchors before writing, so a runtime with different source layout needs a port.

```bash
python tools/online_bypass/prepare_speco_online_bypass.py \
  --vllm "$VLLM_PACKAGE" --verl "$VERL_PACKAGE" \
  --uni-agent "$UNI_AGENT_PACKAGE" --speco "$SPECO_PACKAGE"
```

For the experiment launcher, use colocate_async DSpark with parameter_sync_step=1, rollout log-prob calculation, the drafter data buffer, 512 capture rows and a writable SPECO_ONLINE_ROLLOUT_HIDDEN_DIR. Set collect_hidden_states_from_rollout=true and collect_hidden_states_from_old_logprob=false. Set algorithm.rollout_correction.bypass_mode=true and actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode with PPO clip. The existing veRL bypass then uses rollout log-probs after SPECO validates and ingests hidden windows by session and target revision.

The branch preserves the source overlay for review. Its standalone tests cover the probe and window validation.

```bash
python -m pytest -q tools/online_bypass/test_speco_rollout_hidden_probe.py
```
