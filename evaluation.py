from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def build_user_positive_items(ratings: pd.DataFrame, threshold: float = 0.6) -> Dict[int, List[int]]:
    """
    Build mapping from user_id to list of positively rated items in the test set.

    Parameters
    ----------
    ratings : pd.DataFrame
        Test ratings with a 'reward' column in [0, 1].
    threshold : float
        Reward threshold above which an item is considered relevant.
    """
    positives: Dict[int, List[int]] = {}
    for _, row in ratings.iterrows():
        user_id = int(row["user_id"])
        item_id = int(row["item_id"])
        reward = float(row["reward"])
        if reward >= threshold:
            positives.setdefault(user_id, []).append(item_id)
    return positives


def precision_recall_at_k(
    user_positive_items: Dict[int, List[int]],
    user_recommendations: Dict[int, List[int]],
    k: int = 10,
) -> Tuple[float, float]:
    """
    Compute macro-averaged Precision@K and Recall@K.
    """
    precisions: List[float] = []
    recalls: List[float] = []

    for user_id, positives in user_positive_items.items():
        recs = user_recommendations.get(user_id, [])[:k]
        if len(recs) == 0:
            continue

        pos_set = set(positives)
        rec_set = set(recs)

        n_true_positives = len(pos_set & rec_set)
        precision = n_true_positives / len(rec_set) if rec_set else 0.0
        recall = n_true_positives / len(pos_set) if pos_set else 0.0

        precisions.append(precision)
        recalls.append(recall)

    if not precisions:
        return 0.0, 0.0

    return float(np.mean(precisions)), float(np.mean(recalls))


def compute_cumulative_regret(regret_sequence: List[float]) -> float:
    """
    Total cumulative regret after T rounds.
    """
    if not regret_sequence:
        return 0.0
    return float(regret_sequence[-1])


def compute_average_reward(reward_sequence: List[float]) -> float:
    """
    Compute average reward per interaction.
    
    Parameters
    ----------
    reward_sequence : List[float]
        Sequence of rewards (can be cumulative or instantaneous).
        
    Returns
    -------
    float
        Average reward. If cumulative rewards are provided, computes
        average incremental reward.
    """
    if not reward_sequence:
        return 0.0
    
    # If we have cumulative rewards, compute incremental rewards
    if len(reward_sequence) == 1:
        return float(reward_sequence[0])
    
    # Check if it's cumulative (monotonically increasing)
    is_cumulative = reward_sequence[-1] >= reward_sequence[0] and len(reward_sequence) > 1
    
    if is_cumulative:
        # Compute incremental rewards
        incremental = [reward_sequence[0]]
        for i in range(1, len(reward_sequence)):
            incremental.append(reward_sequence[i] - reward_sequence[i-1])
        return float(np.mean(incremental))
    else:
        return float(np.mean(reward_sequence))

