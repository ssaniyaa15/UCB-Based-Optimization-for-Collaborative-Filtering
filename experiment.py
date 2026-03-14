"""
Comprehensive experiment script for comparing recommender systems.

This script runs experiments comparing:
- Random Recommender
- SGD Matrix Factorization
- LinUCB + OCO Model

It generates comprehensive evaluation graphs and metrics.
"""

import time
from typing import Dict, List, Tuple

import numpy as np

from baseline_models import MatrixFactorizationSGD, RandomRecommender
from data_loader import (
    build_user_item_sets,
    load_movielens_100k,
    normalize_ratings,
    train_test_split_ratings,
)
from evaluation import build_user_positive_items, precision_recall_at_k
from plots import (
    plot_arm_selection_frequency,
    plot_comparison_learning_curves,
    plot_comparison_regret,
    plot_comprehensive_comparison,
)
from recommender_system import LinUCBOCORecommender


def run_comprehensive_experiment(
    data_dir: str = "data/ml-100k",
    k: int = 10,
    alpha: float = 0.5,
    lambda_var: float = 0.1,
    oco_eta0: float = 0.5,
) -> Dict[str, any]:
    """
    Run comprehensive experiment comparing all models.
    
    Returns
    -------
    results : Dict
        Dictionary containing all metrics and model objects.
    """
    print("=" * 70)
    print("COMPREHENSIVE RECOMMENDER SYSTEM EXPERIMENT")
    print("=" * 70)
    print("\n1. Loading and preprocessing data...")
    
    # Load and preprocess data
    ratings, users, items = load_movielens_100k(data_dir=data_dir)
    ratings = normalize_ratings(ratings)
    train_ratings, test_ratings = train_test_split_ratings(ratings, test_size=0.2)
    
    print(f"   - Training interactions: {len(train_ratings)}")
    print(f"   - Test interactions: {len(test_ratings)}")
    print(f"   - Users: {len(users)}")
    print(f"   - Items: {len(items)}")
    
    user_seen_train = build_user_item_sets(train_ratings)
    item_ids = sorted(items["item_id"].astype(int).tolist())
    user_ids = sorted(ratings["user_id"].unique().astype(int).tolist())
    
    user_id_to_index: Dict[int, int] = {uid: i for i, uid in enumerate(user_ids)}
    item_id_to_index: Dict[int, int] = {iid: i for i, iid in enumerate(item_ids)}
    
    # Build test positives
    user_positive_items = build_user_positive_items(test_ratings, threshold=0.6)
    print(f"   - Users with positive items in test set: {len(user_positive_items)}")
    
    results = {
        "models": {},
        "metrics": {},
        "training_times": {},
        "recommendations": {},
    }
    
    # ========================================================================
    # Model 1: LinUCB + OCO
    # ========================================================================
    print("\n2. Training LinUCB + OCO Model...")
    start_time = time.time()
    
    bandit_rec = LinUCBOCORecommender(
        ratings_train=train_ratings,
        users=users,
        items=items,
        alpha=alpha,
        lambda_var=lambda_var,
        oco_eta0=oco_eta0,
    )
    bandit_rec.train_online()
    
    results["models"]["LinUCB+OCO"] = bandit_rec
    results["training_times"]["LinUCB+OCO"] = bandit_rec.training_time
    print(f"   - Training time: {bandit_rec.training_time:.2f} s")
    print(f"   - Cumulative regret: {bandit_rec.cumulative_regret[-1]:.4f}")
    
    # ========================================================================
    # Model 2: Random Recommender
    # ========================================================================
    print("\n3. Training Random Recommender...")
    start_time = time.time()
    
    random_rec = RandomRecommender(
        item_ids=item_ids,
        user_seen_items=user_seen_train,
        random_state=42,
        track_metrics=True,
    )
    random_rec.train_online(train_ratings)
    
    results["models"]["Random"] = random_rec
    results["training_times"]["Random"] = time.time() - start_time
    print(f"   - Training time: {results['training_times']['Random']:.2f} s")
    
    # ========================================================================
    # Model 3: SGD Matrix Factorization
    # ========================================================================
    print("\n4. Training SGD Matrix Factorization...")
    start_time = time.time()
    
    mf_model = MatrixFactorizationSGD(
        n_users=len(user_ids),
        n_items=len(item_ids),
        n_factors=20,
        lr=0.05,
        reg=0.02,
        random_state=42,
        track_metrics=True,
    )
    mf_model.fit_online(
        ratings_train=train_ratings,
        user_id_to_index=user_id_to_index,
        item_id_to_index=item_id_to_index,
        n_epochs=1,
    )
    
    results["models"]["MF-SGD"] = mf_model
    results["training_times"]["MF-SGD"] = mf_model.training_time
    print(f"   - Training time: {mf_model.training_time:.2f} s")
    
    # ========================================================================
    # Generate Recommendations
    # ========================================================================
    print("\n5. Generating recommendations for test users...")
    
    bandit_recs: Dict[int, List[int]] = {}
    random_recs: Dict[int, List[int]] = {}
    mf_recs: Dict[int, List[int]] = {}
    
    for user_id in user_positive_items.keys():
        bandit_recs[user_id] = bandit_rec.recommend_top_k(user_id, k=k)
        random_recs[user_id] = random_rec.recommend_top_k(user_id, k=k)
        mf_recs[user_id] = mf_model.recommend_top_k(
            user_id=user_id,
            user_id_to_index=user_id_to_index,
            item_ids=item_ids,
            item_id_to_index=item_id_to_index,
            user_seen_items=user_seen_train,
            k=k,
        )
    
    results["recommendations"]["LinUCB+OCO"] = bandit_recs
    results["recommendations"]["Random"] = random_recs
    results["recommendations"]["MF-SGD"] = mf_recs
    
    # ========================================================================
    # Evaluate Metrics
    # ========================================================================
    print("\n6. Evaluating models...")
    
    bandit_prec, bandit_rec_k = precision_recall_at_k(user_positive_items, bandit_recs, k=k)
    random_prec, random_rec_k = precision_recall_at_k(user_positive_items, random_recs, k=k)
    mf_prec, mf_rec_k = precision_recall_at_k(user_positive_items, mf_recs, k=k)
    
    results["metrics"]["Precision@K"] = {
        "LinUCB+OCO": bandit_prec,
        "Random": random_prec,
        "MF-SGD": mf_prec,
    }
    results["metrics"]["Recall@K"] = {
        "LinUCB+OCO": bandit_rec_k,
        "Random": random_rec_k,
        "MF-SGD": mf_rec_k,
    }
    
    # ========================================================================
    # Generate Comparison Graphs
    # ========================================================================
    print("\n7. Generating comparison graphs...")
    
    # Learning curves comparison
    learning_curves = {
        "LinUCB+OCO": bandit_rec.cumulative_rewards,
        "Random": random_rec.cumulative_rewards if len(random_rec.cumulative_rewards) > 0 else [],
        "MF-SGD": mf_model.cumulative_rewards if len(mf_model.cumulative_rewards) > 0 else [],
    }
    # Filter out empty lists
    learning_curves = {k: v for k, v in learning_curves.items() if len(v) > 0}
    plot_comparison_learning_curves(learning_curves)
    print("   - Saved: comparison_learning_curves.png")
    
    # Regret comparison
    regret_curves = {
        "LinUCB+OCO": bandit_rec.cumulative_regret,
        "Random": random_rec.cumulative_regret if len(random_rec.cumulative_regret) > 0 else [],
        "MF-SGD": mf_model.cumulative_regret if len(mf_model.cumulative_regret) > 0 else [],
    }
    # Filter out empty lists
    regret_curves = {k: v for k, v in regret_curves.items() if len(v) > 0}
    plot_comparison_regret(regret_curves)
    print("   - Saved: comparison_regret.png")
    
    # Comprehensive comparison (Precision@K and Recall@K)
    model_names = ["Random", "MF-SGD", "LinUCB+OCO"]
    precisions = [random_prec, mf_prec, bandit_prec]
    recalls = [random_rec_k, mf_rec_k, bandit_rec_k]
    plot_comprehensive_comparison(model_names, precisions, recalls)
    print("   - Saved: comprehensive_comparison.png")
    
    # Arm selection frequency (only for LinUCB+OCO)
    plot_arm_selection_frequency(bandit_rec.arm_selection_counts)
    print("   - Saved: arm_selection_frequency.png")
    
    # ========================================================================
    # Print Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)
    
    print(f"\nTest Set: {len(user_positive_items)} users with positive items")
    print(f"Recommendation list size: K={k}\n")
    
    print("Precision@K:")
    print(f"  Random      : {random_prec:.4f}")
    print(f"  MF-SGD      : {mf_prec:.4f}")
    print(f"  LinUCB+OCO  : {bandit_prec:.4f}")
    
    print("\nRecall@K:")
    print(f"  Random      : {random_rec_k:.4f}")
    print(f"  MF-SGD      : {mf_rec_k:.4f}")
    print(f"  LinUCB+OCO  : {bandit_rec_k:.4f}")
    
    print("\nTraining Times:")
    print(f"  Random      : {results['training_times']['Random']:.2f} s")
    print(f"  MF-SGD      : {results['training_times']['MF-SGD']:.2f} s")
    print(f"  LinUCB+OCO  : {results['training_times']['LinUCB+OCO']:.2f} s")
    
    print("\nCumulative Regret (final):")
    if len(random_rec.cumulative_regret) > 0:
        print(f"  Random      : {random_rec.cumulative_regret[-1]:.4f}")
    else:
        print("  Random      : N/A (not tracked)")
    if len(mf_model.cumulative_regret) > 0:
        print(f"  MF-SGD      : {mf_model.cumulative_regret[-1]:.4f}")
    else:
        print("  MF-SGD      : N/A (not tracked)")
    print(f"  LinUCB+OCO  : {bandit_rec.cumulative_regret[-1]:.4f}")
    
    print("\n" + "=" * 70)
    print("All plots saved to outputs/ directory")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    results = run_comprehensive_experiment(
        data_dir="data/ml-100k",
        k=10,
        alpha=0.5,
        lambda_var=0.1,
        oco_eta0=0.5,
    )
