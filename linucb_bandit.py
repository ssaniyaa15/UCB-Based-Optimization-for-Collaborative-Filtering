from typing import Iterable, List, Optional

import numpy as np


class LinUCBBandit:
    """
    LinUCB contextual multi-armed bandit.

    For each arm a (movie), we maintain:
    - A_a in R^{d x d}: covariance matrix
    - b_a in R^{d}: response vector
    - theta_a = A_a^{-1} b_a

    The score for arm a at time t with context x_t is:

        p_t(a) = theta_a^T x_t + alpha * sqrt(x_t^T A_a^{-1} x_t) + variance_bonus

    where `variance_bonus` is an external quantity (e.g. based on user-item variance).
    """

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        alpha: float = 0.1,
        lambda_reg: float = 1.0,
    ) -> None:
        self.n_arms = n_arms
        self.d = context_dim
        self.alpha = alpha
        self.lambda_reg = lambda_reg

        # Initialize A_a as lambda * I, b_a as zero
        self.A = np.array([np.eye(self.d) * self.lambda_reg for _ in range(n_arms)], dtype=np.float64)
        self.b = np.zeros((n_arms, self.d), dtype=np.float64)

    def _theta(self, arm: int) -> np.ndarray:
        A_inv = np.linalg.inv(self.A[arm])
        return A_inv @ self.b[arm]

    def select_arm(
        self,
        context: np.ndarray,
        candidate_arms: Optional[Iterable[int]] = None,
        variance_bonuses: Optional[np.ndarray] = None,
    ) -> int:
        """
        Select an arm according to the LinUCB rule.

        Parameters
        ----------
        context : np.ndarray
            User context vector x_t in R^d.
        candidate_arms : iterable of int, optional
            Subset of arms to consider. If None, consider all arms.
        variance_bonuses : np.ndarray, optional
            Array of shape (n_arms,) of additive variance-based bonuses.

        Returns
        -------
        arm : int
            Index of selected arm.
        """
        x = context.reshape(-1, 1)

        if candidate_arms is None:
            candidate_arms = range(self.n_arms)
        cand_list: List[int] = list(candidate_arms)

        best_arm = cand_list[0]
        best_score = -np.inf

        for a in cand_list:
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]
            mean_reward = float(theta_a @ x[:, 0])
            conf = self.alpha * float(np.sqrt(x.T @ A_inv @ x))
            bonus = 0.0
            if variance_bonuses is not None:
                bonus = float(variance_bonuses[a])

            score = mean_reward + conf + bonus
            if score > best_score:
                best_score = score
                best_arm = a

        return best_arm

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        """
        Update LinUCB statistics for a given arm and observed reward.
        """
        x = context.reshape(-1, 1)
        self.A[arm] += x @ x.T
        self.b[arm] += (reward * x[:, 0])

