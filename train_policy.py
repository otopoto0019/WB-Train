"""Compatibility entry point for single-policy training."""
from wb.training.cli import main
from wb.models.policy import Policy, EmbeddingPolicy
from wb.models.value import PolicyWithBaseline, EmbeddingPolicyWithBaseline
from wb.models.checkpoint import save_policy, expand_candidate_weights
from wb.features.encoder import inputs, input_parts, policy_inputs, history_features
from wb.training.episode import play_episode, episode_steps

if __name__ == "__main__":
    main()
