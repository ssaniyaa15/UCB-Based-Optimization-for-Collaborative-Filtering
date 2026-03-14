import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_loader import build_user_item_sets
from feature_engineering import build_user_features, build_item_features
from linucb_bandit import LinUCBBandit
from oco_optimizer import OCOUserPreferenceOptimizer


class LinUCBOCORecommender:
    """
    Hybrid recommender using LinUCB contextual bandit + OCO-updated user preferences.

    - Context x_t is the concatenation of:
        [static_user_features, dynamic_user_preference_vector]
    - LinUCB maintains arm-specific linear models over this context space.
    - OCO maintains per-user preference vectors over item feature space,
      updated via online convex optimization.

    Additionally, we incorporate a variance-based exploration bonus:

        p_t(a) = theta_a^T x_t + alpha * sqrt(x_t^T A_a^{-1} x_t) + lambda_var * Var(user, item)

    where Var(user, item) is estimated online via Welford's algorithm.
    """

    def __init__(
        self,
        ratings_train: pd.DataFrame,
        users: pd.DataFrame,
        items: pd.DataFrame,
        alpha: float = 0.5,
        lambda_var: float = 0.1,
        oco_eta0: float = 0.5,
        negative_samples: int = 19,
        random_state: int = 42,
    ) -> None:
        self.ratings_train = ratings_train
        self.users_df = users
        self.items_df = items
        self.alpha = alpha
        self.lambda_var = lambda_var
        self.negative_samples = negative_samples
        self.random_state = np.random.RandomState(random_state)

        # Build feature representations
        self.user_features, self.user_feat_dim = build_user_features(self.users_df)
        self.item_features, self.item_feat_dim = build_item_features(self.items_df)

        # Maps for ids to contiguous indices
        self.user_ids = sorted(self.user_features.keys())
        self.item_ids = sorted(self.item_features.keys())
        self.user_id_to_index: Dict[int, int] = {uid: i for i, uid in enumerate(self.user_ids)}
        self.item_id_to_index: Dict[int, int] = {iid: i for i, iid in enumerate(self.item_ids)}

        self.n_arms = len(self.item_ids)
        self.context_dim = self.user_feat_dim + self.item_feat_dim

        # LinUCB bandit over movie arms
        self.bandit = LinUCBBandit(
            n_arms=self.n_arms,
            context_dim=self.context_dim,
            alpha=self.alpha,
        )
        # OCO optimizer over user preference vectors in item-feature space
        self.oco = OCOUserPreferenceOptimizer(pref_dim=self.item_feat_dim, eta0=oco_eta0)

        # Track items seen per user for recommendation exclusion
        self.user_seen_items = build_user_item_sets(self.ratings_train)

        # Online variance estimation for user-item rewards using Welford's algorithm
        self._var_count: Dict[Tuple[int, int], int] = {}
        self._var_mean: Dict[Tuple[int, int], float] = {}
        self._var_M2: Dict[Tuple[int, int], float] = {}

        # Logs for learning curves and regret
        self.cumulative_rewards: List[float] = []
        self.cumulative_regret: List[float] = []
        self.arm_selection_counts: Dict[int, int] = {}
        self.training_time: float = 0.0

    def _user_context(self, user_id: int) -> np.ndarray:
        """
        Build the current context vector for a user.
        """
        static_feat = self.user_features[user_id]
        pref_vec = self.oco.get_pref(user_id)
        return np.concatenate([static_feat, pref_vec]).astype(np.float32)

    def _reward_variance(self, user_id: int, item_id: int) -> float:
        key = (user_id, item_id)
        n = self._var_count.get(key, 0)
        if n <= 1:
            return 0.0
        M2 = self._var_M2.get(key, 0.0)
        return max(M2 / (n - 1), 0.0)

    def _update_variance(self, user_id: int, item_id: int, reward: float) -> None:
        key = (user_id, item_id)
        n = self._var_count.get(key, 0)
        if n == 0:
            self._var_count[key] = 1
            self._var_mean[key] = float(reward)
            self._var_M2[key] = 0.0
        else:
            n_new = n + 1
            mean_old = self._var_mean[key]
            mean_new = mean_old + (reward - mean_old) / n_new
            M2_old = self._var_M2[key]
            M2_new = M2_old + (reward - mean_old) * (reward - mean_new)

            self._var_count[key] = n_new
            self._var_mean[key] = mean_new
            self._var_M2[key] = M2_new

    def _sample_negative_items(self, user_id: int, true_item_id: int) -> List[int]:
        """
        Sample a set of negative items for a user to approximate an online recommendation slate.
        """
        all_items = np.array(self.item_ids)
        seen = self.user_seen_items.get(user_id, set())
        mask = np.isin(all_items, list(seen), invert=True)
        candidate_negatives = all_items[mask]
        if len(candidate_negatives) == 0:
            return []
        n_samples = min(self.negative_samples, len(candidate_negatives))
        sampled = self.random_state.choice(candidate_negatives, size=n_samples, replace=False)
        return list(sampled)

    def train_online(self) -> None:
        """
        Run an online simulation over the training ratings.

        For each true interaction (user, item, reward), we construct a slate consisting of:
        - the actually interacted item (with reward in [0, 1])
        - a set of negative sampled items (assumed reward 0 if chosen)

        We then let LinUCB select an arm from this slate, observe reward, and update:
        - LinUCB parameters for the selected arm
        - OCO user preferences using item features
        - Online variance statistics for the (user, item) pair

        Regret is measured relative to an oracle that always picks the true item.
        """
        start_time = time.time()

        cum_reward = 0.0
        cum_regret = 0.0

        # Ensure normalized reward column exists
        if "reward" not in self.ratings_train.columns:
            raise ValueError("ratings_train must contain a 'reward' column in [0, 1].")

        for _, row in self.ratings_train.iterrows():
            user_id = int(row["user_id"])
            true_item_id = int(row["item_id"])
            reward_true = float(row["reward"])

            user_ctx = self._user_context(user_id)

            # Construct candidate slate
            negatives = self._sample_negative_items(user_id, true_item_id)
            candidate_items = [true_item_id] + negatives
            candidate_arm_indices = [self.item_id_to_index[iid] for iid in candidate_items]

            # Variance-based bonuses for these arms
            variance_bonuses = np.zeros(self.n_arms, dtype=np.float32)
            for iid in candidate_items:
                arm_idx = self.item_id_to_index[iid]
                var = self._reward_variance(user_id, iid)
                variance_bonuses[arm_idx] = self.lambda_var * var

            # Select arm with LinUCB
            chosen_arm_idx = self.bandit.select_arm(
                context=user_ctx,
                candidate_arms=candidate_arm_indices,
                variance_bonuses=variance_bonuses,
            )
            chosen_item_id = self.item_ids[chosen_arm_idx]

            # Determine observed reward
            if chosen_item_id == true_item_id:
                reward = reward_true
            else:
                reward = 0.0

            # Update bandit
            self.bandit.update(chosen_arm_idx, user_ctx, reward)

            # OCO update: predict via item features
            item_vec = self.item_features[chosen_item_id]
            w_u = self.oco.get_pref(user_id)
            prediction = float(w_u @ item_vec)
            self.oco.update(user_id, item_vec, reward, prediction)

            # Update variance estimates for the (user, chosen_item) pair
            self._update_variance(user_id, chosen_item_id, reward)

            # Log statistics
            cum_reward += reward
            best_possible = reward_true  # oracle always picks true item
            inst_regret = best_possible - reward
            cum_regret += inst_regret

            self.cumulative_rewards.append(cum_reward)
            self.cumulative_regret.append(cum_regret)

            self.arm_selection_counts[chosen_arm_idx] = self.arm_selection_counts.get(chosen_arm_idx, 0) + 1

        self.training_time = time.time() - start_time

    def recommend_top_k(self, user_id: int, k: int = 10) -> List[int]:
        """
        Recommend top-K items for a user after training.

        We use LinUCB's mean reward estimate (theta_a^T x_t) for ranking,
        ignoring the exploration bonus at evaluation time.
        """
        user_ctx = self._user_context(user_id)
        x = user_ctx.reshape(-1, 1)

        scores = []
        for arm_idx, item_id in enumerate(self.item_ids):
            A_inv = np.linalg.inv(self.bandit.A[arm_idx])
            theta_a = A_inv @ self.bandit.b[arm_idx]
            mean_reward = float(theta_a @ x[:, 0])
            scores.append((item_id, mean_reward))

        # Exclude items already seen in training
        seen = self.user_seen_items.get(user_id, set())
        scores = [(iid, s) for iid, s in scores if iid not in seen]
        scores.sort(key=lambda t: t[1], reverse=True)

        top_k = [iid for iid, _ in scores[:k]]
        return top_k

