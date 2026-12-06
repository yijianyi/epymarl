from dataclasses import dataclass


@dataclass(frozen=True)
class IndividualRewardConfig:
    mode: str = "team_shared"


def compute_shaped_rewards(*, team_reward_by_agent, **unused_inputs):
    return team_reward_by_agent, {}
