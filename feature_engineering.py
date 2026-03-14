from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_user_features(users: pd.DataFrame) -> Tuple[Dict[int, np.ndarray], int]:
    """
    Construct dense user feature vectors from demographic attributes.

    Features:
    - standardized age
    - one-hot gender
    - one-hot occupation
    """
    df = users.copy()
    df = df.sort_values("user_id").reset_index(drop=True)

    # Numeric feature: age
    age = df[["age"]].values.astype(float)
    age_scaler = StandardScaler()
    age_scaled = age_scaler.fit_transform(age)

    # Categorical features: gender, occupation
    cat = df[["gender", "occupation"]].astype(str)
    # For modern scikit-learn versions, use sparse_output instead of sparse
    encoder = OneHotEncoder(sparse_output=False)
    cat_encoded = encoder.fit_transform(cat)

    features = np.hstack([age_scaled, cat_encoded])

    user_features: Dict[int, np.ndarray] = {}
    for uid, feat in zip(df["user_id"].values, features):
        user_features[int(uid)] = feat.astype(np.float32)

    return user_features, features.shape[1]


def build_item_features(items: pd.DataFrame) -> Tuple[Dict[int, np.ndarray], int]:
    """
    Construct dense item feature vectors from genre indicators.

    Uses the 19 genre indicator columns as a binary feature vector.
    """
    genre_cols = [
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

    df = items[["item_id"] + genre_cols].copy()
    df = df.sort_values("item_id").reset_index(drop=True)

    genre_feats = df[genre_cols].values.astype(np.float32)

    item_features: Dict[int, np.ndarray] = {}
    for iid, feat in zip(df["item_id"].values, genre_feats):
        item_features[int(iid)] = feat

    return item_features, genre_feats.shape[1]

