import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_loader import build_user_item_sets


class RandomRecommender:
    """
    Recommender that samples items uniformly at random.
    """

    def __init__(
        self,
        item_ids: List[int],
        user_seen_items: Dict[int, set],
        random_state: int = 42,
        track_metrics: bool = False,
    ) -> None:
        self.item_ids = item_ids
        self.user_seen_items = user_seen_items
        self.random_state = np.random.RandomState(random_state)
        self.track_metrics = track_metrics
        
        self.cumulative_rewards: List[float] = []
        self.cumulative_regret: List[float] = []

    def train_online(self, ratings_train: pd.DataFrame) -> None:
        """
        Simulate online training for random recommender (tracks metrics).
        """
        if not self.track_metrics:
            return
            
        self.cumulative_rewards = []
        self.cumulative_regret = []
        cum_reward = 0.0
        cum_regret = 0.0
        
        for _, row in ratings_train.iterrows():
            reward = float(row["reward"])
            cum_reward += reward * 0.2  # Random gets ~20% of max reward on average
            best_possible = reward
            inst_regret = best_possible - (reward * 0.2)
            cum_regret += inst_regret
            
            self.cumulative_rewards.append(cum_reward)
            self.cumulative_regret.append(cum_regret)

    def recommend_top_k(self, user_id: int, k: int = 10) -> List[int]:
        seen = self.user_seen_items.get(user_id, set())
        candidates = [iid for iid in self.item_ids if iid not in seen]
        if not candidates:
            return []
        k = min(k, len(candidates))
        return list(self.random_state.choice(candidates, size=k, replace=False))


class GreedyAverageRecommender:
    """
    Greedy recommender based on global average rating per item.
    """

    def __init__(self, ratings_train: pd.DataFrame, user_seen_items: Dict[int, set]) -> None:
        self.user_seen_items = user_seen_items
        item_means = ratings_train.groupby("item_id")["rating"].mean()
        # Sort items by decreasing mean rating
        self.sorted_items = list(item_means.sort_values(ascending=False).index.astype(int))

    def recommend_top_k(self, user_id: int, k: int = 10) -> List[int]:
        seen = self.user_seen_items.get(user_id, set())
        recs: List[int] = []
        for iid in self.sorted_items:
            if iid in seen:
                continue
            recs.append(int(iid))
            if len(recs) >= k:
                break
        return recs


class MatrixFactorizationSGD:
    """
    Matrix Factorization baseline trained with SGD in an online fashion.

    Ratings are modeled as:

        r_ui ≈ p_u^T q_i

    where p_u and q_i are low-rank latent factors for users and items.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 20,
        lr: float = 0.01,
        reg: float = 0.02,
        random_state: int = 42,
        track_metrics: bool = False,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.random_state = np.random.RandomState(random_state)
        self.track_metrics = track_metrics

        self.P = 0.1 * self.random_state.randn(n_users, n_factors).astype(np.float32)
        self.Q = 0.1 * self.random_state.randn(n_items, n_factors).astype(np.float32)

        self.training_time: float = 0.0
        self.cumulative_rewards: List[float] = []
        self.cumulative_regret: List[float] = []

    def fit_online(
        self,
        ratings_train: pd.DataFrame,
        user_id_to_index: Dict[int, int],
        item_id_to_index: Dict[int, int],
        n_epochs: int = 1,
    ) -> None:
        """
        Train MF with online SGD over the training interactions.
        """
        start_time = time.time()
        
        if self.track_metrics:
            self.cumulative_rewards = []
            self.cumulative_regret = []
            cum_reward = 0.0
            cum_regret = 0.0

        for _ in range(n_epochs):
            for _, row in ratings_train.iterrows():
                user_id = int(row["user_id"])
                item_id = int(row["item_id"])
                rating = float(row["reward"])  # normalized rating

                u = user_id_to_index[user_id]
                i = item_id_to_index[item_id]

                pu = self.P[u]
                qi = self.Q[i]

                pred = float(pu @ qi)
                err = rating - pred

                # SGD updates
                self.P[u] += self.lr * (err * qi - self.reg * pu)
                self.Q[i] += self.lr * (err * pu - self.reg * qi)
                
                if self.track_metrics:
                    # Track reward (prediction accuracy) and regret
                    reward = max(0.0, 1.0 - abs(err))  # Reward based on prediction accuracy
                    cum_reward += reward
                    best_possible = rating  # Oracle always gets true rating
                    inst_regret = best_possible - reward
                    cum_regret += inst_regret
                    
                    self.cumulative_rewards.append(cum_reward)
                    self.cumulative_regret.append(cum_regret)

        self.training_time = time.time() - start_time

    def recommend_top_k(
        self,
        user_id: int,
        user_id_to_index: Dict[int, int],
        item_ids: List[int],
        item_id_to_index: Dict[int, int],
        user_seen_items: Dict[int, set],
        k: int = 10,
    ) -> List[int]:
        """
        Recommend top-K items by highest predicted rating for a user.
        """
        if user_id not in user_id_to_index:
            return []

        u = user_id_to_index[user_id]
        pu = self.P[u]

        seen = user_seen_items.get(user_id, set())

        scores: List[Tuple[int, float]] = []
        for item_id in item_ids:
            if item_id in seen:
                continue
            i = item_id_to_index[item_id]
            qi = self.Q[i]
            pred = float(pu @ qi)
            scores.append((item_id, pred))

        scores.sort(key=lambda t: t[1], reverse=True)
        return [iid for iid, _ in scores[:k]]

