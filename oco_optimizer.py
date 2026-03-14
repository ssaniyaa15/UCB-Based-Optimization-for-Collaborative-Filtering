from typing import Dict, Tuple

import numpy as np


class OCOUserPreferenceOptimizer:
    """
    Online Convex Optimization (OCO) for user preference vectors.

    We maintain a preference vector w_u for each user u and perform
    online gradient descent updates:

        w_{t+1} = w_t - eta_t * g_t

    where g_t is the subgradient of a convex loss (here, squared loss)
    with respect to w_t, and eta_t is an adaptive learning rate.
    """

    def __init__(
        self,
        pref_dim: int,
        eta0: float = 0.5,
        projection_radius: float = 5.0,
    ) -> None:
        self.pref_dim = pref_dim
        self.eta0 = eta0
        self.projection_radius = projection_radius

        self.user_prefs: Dict[int, np.ndarray] = {}
        self.user_steps: Dict[int, int] = {}

    def get_pref(self, user_id: int) -> np.ndarray:
        """
        Get (or initialize) the preference vector for a user.
        """
        if user_id not in self.user_prefs:
            self.user_prefs[user_id] = np.zeros(self.pref_dim, dtype=np.float32)
            self.user_steps[user_id] = 0
        return self.user_prefs[user_id]

    def _adaptive_eta(self, user_id: int) -> float:
        t = self.user_steps.get(user_id, 0) + 1
        # Diminishing step size ensuring convergence: O(1/sqrt(t))
        return float(self.eta0 / np.sqrt(t))

    def update(
        self,
        user_id: int,
        item_vector: np.ndarray,
        reward: float,
        prediction: float,
    ) -> None:
        """
        Perform an OCO update on the user's preference vector given an interaction.

        We use squared loss:
            L_t(w) = 0.5 * (prediction - reward)^2

        Its gradient w.r.t w is:
            g_t = (prediction - reward) * item_vector
        """
        w = self.get_pref(user_id)
        eta_t = self._adaptive_eta(user_id)
        error = prediction - reward
        g_t = error * item_vector

        w_new = w - eta_t * g_t

        # Project back to an L2-ball to keep parameters bounded (standard in OCO)
        norm = np.linalg.norm(w_new)
        if norm > self.projection_radius:
            w_new = w_new * (self.projection_radius / norm)

        self.user_prefs[user_id] = w_new.astype(np.float32)
        self.user_steps[user_id] = self.user_steps.get(user_id, 0) + 1

    def get_state(self) -> Tuple[Dict[int, np.ndarray], Dict[int, int]]:
        """
        Return internal state for inspection or checkpointing.
        """
        return self.user_prefs, self.user_steps

