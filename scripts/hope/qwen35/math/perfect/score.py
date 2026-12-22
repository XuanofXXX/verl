"""Use the original DAPO profiling judge on the full decoded response."""

from verl.utils.reward_score.math_dapo import compute_score as judge


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return judge(solution_str, ground_truth)
