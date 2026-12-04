#!/usr/bin/env bash
set -euo pipefail

: "${SPECO_ONLINE_ROLLOUT_HIDDEN_DIR:?Set a capture directory visible to rollout workers and the trainer}"
export SPECO_ONLINE_ROLLOUT_HIDDEN_DIR
mkdir -p -- "$SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"

# Pass the experiment's model, dataset, topology and trainer overrides as arguments.
exec python -m verl_speco.main --config-name=speco_v1_trainer "$@" \
    trainer.v1.trainer_mode=colocate_async \
    trainer.v1.colocate_async.parameter_sync_step=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
    actor_rollout_ref.rollout.drafter.training.use_data_buffer=True \
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=False \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_rollout=True \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=512 \
    algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.loss_type=ppo_clip \
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=ppo_clip
