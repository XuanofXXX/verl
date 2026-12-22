"""Rule rewards for the single-turn tasks. ALFWorld and TMax score their own episodes."""

from examples.codecontests.local_reward import compute_score as score_codecontests
from verl.utils.reward_score import default_compute_score


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    scorer = score_codecontests if data_source == "codecontests" else default_compute_score
    return scorer(data_source, solution_str, ground_truth, extra_info=extra_info, **kwargs)
