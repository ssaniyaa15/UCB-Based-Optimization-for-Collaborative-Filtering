import os
from typing import Tuple, Dict

import numpy as np
import pandas as pd


def load_movielens_100k(data_dir: str = "data/ml-100k") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the MovieLens 100K dataset.

    Parameters
    ----------
    data_dir : str
        Directory containing u.data, u.user, u.item.

    Returns
    -------
    ratings : pd.DataFrame
        Columns: user_id, item_id, rating, timestamp (int).
    users : pd.DataFrame
        Columns: user_id, age, gender, occupation, zip.
    items : pd.DataFrame
        Columns: item_id, title, release_date, video_release_date, imdb_url, genres...
    """
    ratings_path = os.path.join(data_dir, "u.data")
    users_path = os.path.join(data_dir, "u.user")
    items_path = os.path.join(data_dir, "u.item")

    if not (os.path.exists(ratings_path) and os.path.exists(users_path) and os.path.exists(items_path)):
        raise FileNotFoundError(
            f"Could not find MovieLens 100K files in {data_dir}. "
            f"Expected u.data, u.user, u.item."
        )

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )

    users = pd.read_csv(
        users_path,
        sep="|",
        header=None,
        names=["user_id", "age", "gender", "occupation", "zip"],
    )

    # u.item has many columns; the last 19 are genre indicators
    item_cols = [
        "item_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children's",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "Film-Noir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "War",
        "Western",
    ]
    items = pd.read_csv(
        items_path,
        sep="|",
        header=None,
        encoding="latin-1",
        names=item_cols,
    )

    return ratings, users, items


def normalize_ratings(ratings: pd.DataFrame, min_rating: float = 1.0, max_rating: float = 5.0) -> pd.DataFrame:
    """
    Normalize ratings to [0, 1].
    """
    r = ratings.copy()
    r["reward"] = (r["rating"] - min_rating) / (max_rating - min_rating)
    return r


def train_test_split_ratings(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split ratings into train and test sets by timestamp (chronological) for online simulation.

    Parameters
    ----------
    ratings : pd.DataFrame
        Ratings with at least columns [user_id, item_id, rating, timestamp].
    test_size : float
        Fraction of interactions to use for testing.
    random_state : int
        Random seed for reproducibility when shuffling within chronological split.
    """
    ratings_sorted = ratings.sort_values("timestamp").reset_index(drop=True)
    n_total = len(ratings_sorted)
    n_test = int(n_total * test_size)
    test = ratings_sorted.iloc[-n_test:].reset_index(drop=True)
    train = ratings_sorted.iloc[: n_total - n_test].reset_index(drop=True)
    return train, test


def build_user_item_sets(ratings: pd.DataFrame) -> Dict[int, set]:
    """
    Build a dictionary mapping user_id -> set of items they have interacted with.
    """
    user_items: Dict[int, set] = {}
    for uid, iid in zip(ratings["user_id"].values, ratings["item_id"].values):
        user_items.setdefault(int(uid), set()).add(int(iid))
    return user_items

