"""
Complete end-to-end testing and evaluation pipeline for recommender systems.

This script runs a comprehensive experiment comparing:
- Random Recommender
- Greedy Recommender  
- Matrix Factorization (SGD)
- LinUCB + OCO Model

Usage:
    python main.py

The script automatically performs:
- Dataset loading and preprocessing
- Model training / online simulation
- Evaluation metrics computation
- Graph generation
- Result comparison with baselines
"""

import time
from typing import Dict, List

import numpy as np

from baseline_models import (
    GreedyAverageRecommender,
    MatrixFactorizationSGD,
    RandomRecommender,
)
from data_loader import (
    build_user_item_sets,
    load_movielens_100k,
    normalize_ratings,
    train_test_split_ratings,
)
from evaluation import (
    build_user_positive_items,
    compute_average_reward,
    compute_cumulative_regret,
    precision_recall_at_k,
)
from plots import (
    plot_arm_distribution,
    plot_learning_curve,
    plot_precision_comparison,
    plot_regret_curve,
)
from recommender_system import LinUCBOCORecommender


def run_complete_experiment(
    data_dir: str = "data/ml-100k",
    k: int = 10,
    simulation_rounds: int = None,
    alpha: float = 0.5,
    lambda_var: float = 0.1,
    oco_eta0: float = 0.5,
    random_state: int = 42,
) -> None:
    """
    Run complete end-to-end experiment pipeline.
    
    Parameters
    ----------
    data_dir : str
        Directory containing MovieLens 100K dataset files.
    k : int
        Number of recommendations to generate (Precision@K, Recall@K).
    simulation_rounds : int, optional
        Number of rounds for online simulation. If None, uses all training data.
    alpha : float
        LinUCB exploration parameter.
    lambda_var : float
        Variance-based exploration bonus scaling.
    oco_eta0 : float
        Initial learning rate for OCO optimizer.
    random_state : int
        Random seed for reproducibility.
    """
    print("=" * 80)
    print("RECOMMENDER SYSTEM EXPERIMENT AND EVALUATION PIPELINE")
    print("=" * 80)
    print()
    
    # ========================================================================
    # STEP 1: Dataset Loading and Preprocessing
    # ========================================================================
    print("STEP 1: Loading and preprocessing MovieLens 100K dataset...")
    print("-" * 80)
    
    try:
        ratings, users, items = load_movielens_100k(data_dir=data_dir)
        print("  [OK] Loaded dataset:")
        print(f"    - Total ratings: {len(ratings)}")
        print(f"    - Users: {len(users)}")
        print(f"    - Items: {len(items)}")
    except FileNotFoundError as e:
        print(f"  [ERROR] {e}")
        print(f"    Please ensure MovieLens 100K dataset is in {data_dir}/")
        print("    Expected files: u.data, u.user, u.item")
        return
    
    # Normalize ratings to [0, 1]
    ratings = normalize_ratings(ratings)
    print("  [OK] Normalized ratings to [0, 1] range")
    
    # Split into train and test sets (chronological)
    train_ratings, test_ratings = train_test_split_ratings(ratings, test_size=0.2)
    print("  [OK] Split dataset:")
    print(f"    - Training interactions: {len(train_ratings)}")
    print(f"    - Test interactions: {len(test_ratings)}")
    
    # Prepare data structures
    user_seen_train = build_user_item_sets(train_ratings)
    item_ids = sorted(items["item_id"].astype(int).tolist())
    user_ids = sorted(ratings["user_id"].unique().astype(int).tolist())
    
    user_id_to_index: Dict[int, int] = {uid: i for i, uid in enumerate(user_ids)}
    item_id_to_index: Dict[int, int] = {iid: i for i, iid in enumerate(item_ids)}
    
    # Limit simulation rounds if specified
    if simulation_rounds is not None and simulation_rounds < len(train_ratings):
        train_ratings = train_ratings.head(simulation_rounds).copy()
        print(f"  [OK] Limited simulation to {simulation_rounds} rounds")
    
    print()
    
    # ========================================================================
    # STEP 2: Model Training / Online Simulation
    # ========================================================================
    print("STEP 2: Training models and running online simulation...")
    print("-" * 80)
    
    models = {}
    training_times = {}
    
    # Model 1: LinUCB + OCO
    print("  Training LinUCB + OCO Model...")
    start_time = time.time()
    bandit_rec = LinUCBOCORecommender(
        ratings_train=train_ratings,
        users=users,
        items=items,
        alpha=alpha,
        lambda_var=lambda_var,
        oco_eta0=oco_eta0,
        random_state=random_state,
    )
    bandit_rec.train_online()
    training_times["LinUCB+OCO"] = bandit_rec.training_time
    models["LinUCB+OCO"] = bandit_rec
    print(f"    [OK] Training completed in {bandit_rec.training_time:.2f} seconds")
    print(f"    [OK] Interactions processed: {len(bandit_rec.cumulative_rewards)}")
    
    # Model 2: Random Recommender
    print("  Training Random Recommender...")
    start_time = time.time()
    random_rec = RandomRecommender(
        item_ids=item_ids,
        user_seen_items=user_seen_train,
        random_state=random_state,
        track_metrics=True,
    )
    random_rec.train_online(train_ratings)
    training_times["Random"] = time.time() - start_time
    models["Random"] = random_rec
    print(f"    [OK] Training completed in {training_times['Random']:.2f} seconds")
    
    # Model 3: Greedy Recommender
    print("  Training Greedy Recommender...")
    start_time = time.time()
    greedy_rec = GreedyAverageRecommender(
        ratings_train=train_ratings,
        user_seen_items=user_seen_train,
    )
    training_times["Greedy"] = time.time() - start_time
    models["Greedy"] = greedy_rec
    print(f"    [OK] Training completed in {training_times['Greedy']:.2f} seconds")
    
    # Model 4: Matrix Factorization (SGD)
    print("  Training Matrix Factorization (SGD)...")
    start_time = time.time()
    mf_model = MatrixFactorizationSGD(
        n_users=len(user_ids),
        n_items=len(item_ids),
        n_factors=20,
        lr=0.05,
        reg=0.02,
        random_state=random_state,
        track_metrics=True,
    )
    mf_model.fit_online(
        ratings_train=train_ratings,
        user_id_to_index=user_id_to_index,
        item_id_to_index=item_id_to_index,
        n_epochs=1,
    )
    training_times["MF-SGD"] = mf_model.training_time
    models["MF-SGD"] = mf_model
    print(f"    [OK] Training completed in {mf_model.training_time:.2f} seconds")
    
    print()
    
    # ========================================================================
    # STEP 3: Generate Recommendations
    # ========================================================================
    print("STEP 3: Generating recommendations for test users...")
    print("-" * 80)
    
    user_positive_items = build_user_positive_items(test_ratings, threshold=0.6)
    print(f"  [OK] Found {len(user_positive_items)} users with positive items in test set")
    
    recommendations = {
        "LinUCB+OCO": {},
        "Random": {},
        "Greedy": {},
        "MF-SGD": {},
    }
    
    for user_id in user_positive_items.keys():
        recommendations["LinUCB+OCO"][user_id] = bandit_rec.recommend_top_k(user_id, k=k)
        recommendations["Random"][user_id] = random_rec.recommend_top_k(user_id, k=k)
        recommendations["Greedy"][user_id] = greedy_rec.recommend_top_k(user_id, k=k)
        recommendations["MF-SGD"][user_id] = mf_model.recommend_top_k(
            user_id=user_id,
            user_id_to_index=user_id_to_index,
            item_ids=item_ids,
            item_id_to_index=item_id_to_index,
            user_seen_items=user_seen_train,
            k=k,
        )
    
    print(f"  [OK] Generated recommendations for {len(user_positive_items)} users")
    print()
    
    # ========================================================================
    # STEP 4: Evaluation Metrics
    # ========================================================================
    print("STEP 4: Computing evaluation metrics...")
    print("-" * 80)
    
    metrics = {
        "Precision@K": {},
        "Recall@K": {},
        "Cumulative Regret": {},
        "Average Reward": {},
        "Training Time": training_times,
    }
    
    # Compute Precision@K and Recall@K
    for model_name in ["Random", "Greedy", "MF-SGD", "LinUCB+OCO"]:
        prec, rec = precision_recall_at_k(
            user_positive_items,
            recommendations[model_name],
            k=k,
        )
        metrics["Precision@K"][model_name] = prec
        metrics["Recall@K"][model_name] = rec
    
    # Compute Cumulative Regret
    metrics["Cumulative Regret"]["LinUCB+OCO"] = compute_cumulative_regret(
        bandit_rec.cumulative_regret
    )
    if len(random_rec.cumulative_regret) > 0:
        metrics["Cumulative Regret"]["Random"] = compute_cumulative_regret(
            random_rec.cumulative_regret
        )
    if len(mf_model.cumulative_regret) > 0:
        metrics["Cumulative Regret"]["MF-SGD"] = compute_cumulative_regret(
            mf_model.cumulative_regret
        )
    
    # Compute Average Reward
    metrics["Average Reward"]["LinUCB+OCO"] = compute_average_reward(
        bandit_rec.cumulative_rewards
    )
    if len(random_rec.cumulative_rewards) > 0:
        metrics["Average Reward"]["Random"] = compute_average_reward(
            random_rec.cumulative_rewards
        )
    if len(mf_model.cumulative_rewards) > 0:
        metrics["Average Reward"]["MF-SGD"] = compute_average_reward(
            mf_model.cumulative_rewards
        )
    
    print("  [OK] All metrics computed")
    print()
    
    # ========================================================================
    # STEP 5: Generate Graphs
    # ========================================================================
    print("STEP 5: Generating evaluation graphs...")
    print("-" * 80)
    
    # Graph 1 – Precision@10 comparison
    plot_precision_comparison(
        model_names=["Random", "Greedy", "MF-SGD", "LinUCB+OCO"],
        precisions=[
            metrics["Precision@K"]["Random"],
            metrics["Precision@K"]["Greedy"],
            metrics["Precision@K"]["MF-SGD"],
            metrics["Precision@K"]["LinUCB+OCO"],
        ],
    )
    print("  [OK] Saved: results/precision_comparison.png")
    
    # Graph 2 – Regret vs Time (where available)
    regret_curves = {
        "Random": getattr(random_rec, "cumulative_regret", []),
        "MF-SGD": getattr(mf_model, "cumulative_regret", []),
        "LinUCB+OCO": bandit_rec.cumulative_regret,
    }
    plot_regret_curve(regret_curves)
    print("  [OK] Saved: results/regret_curve.png")
    
    # Graph 3 – Learning curve (average reward vs time)
    reward_curves = {
        "Random": getattr(random_rec, "cumulative_rewards", []),
        "MF-SGD": getattr(mf_model, "cumulative_rewards", []),
        "LinUCB+OCO": bandit_rec.cumulative_rewards,
    }
    plot_learning_curve(reward_curves)
    print("  [OK] Saved: results/learning_curve.png")
    
    # Graph 4 – Movie arm selection distribution (top 10 movies)
    # Map arm indices back to movie IDs
    movie_selection_counts = {
        str(bandit_rec.item_ids[arm_idx]): count
        for arm_idx, count in bandit_rec.arm_selection_counts.items()
    }
    plot_arm_distribution(movie_selection_counts, top_k=10)
    print("  [OK] Saved: results/arm_distribution.png")
    
    print()
    
    # ========================================================================
    # STEP 6: Print Results
    # ========================================================================
    print("=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print()
    
    # Format results as requested
    print("Random Recommender")
    print(f"  Precision@{k}: {metrics['Precision@K']['Random']:.4f}")
    print(f"  Recall@{k}: {metrics['Recall@K']['Random']:.4f}")
    if "Random" in metrics["Average Reward"]:
        print(f"  Average Reward: {metrics['Average Reward']['Random']:.4f}")
    if "Random" in metrics["Cumulative Regret"]:
        print(f"  Cumulative Regret: {metrics['Cumulative Regret']['Random']:.4f}")
    print(f"  Training Time: {metrics['Training Time']['Random']:.2f} s")
    print()
    
    print("Greedy Recommender")
    print(f"  Precision@{k}: {metrics['Precision@K']['Greedy']:.4f}")
    print(f"  Recall@{k}: {metrics['Recall@K']['Greedy']:.4f}")
    print(f"  Training Time: {metrics['Training Time']['Greedy']:.2f} s")
    print()
    
    print("Matrix Factorization (SGD)")
    print(f"  Precision@{k}: {metrics['Precision@K']['MF-SGD']:.4f}")
    print(f"  Recall@{k}: {metrics['Recall@K']['MF-SGD']:.4f}")
    if "MF-SGD" in metrics["Average Reward"]:
        print(f"  Average Reward: {metrics['Average Reward']['MF-SGD']:.4f}")
    if "MF-SGD" in metrics["Cumulative Regret"]:
        print(f"  Cumulative Regret: {metrics['Cumulative Regret']['MF-SGD']:.4f}")
    print(f"  Training Time: {metrics['Training Time']['MF-SGD']:.2f} s")
    print()
    
    print("LinUCB + OCO")
    print(f"  Precision@{k}: {metrics['Precision@K']['LinUCB+OCO']:.4f}")
    print(f"  Recall@{k}: {metrics['Recall@K']['LinUCB+OCO']:.4f}")
    print(f"  Average Reward: {metrics['Average Reward']['LinUCB+OCO']:.4f}")
    print(f"  Cumulative Regret: {metrics['Cumulative Regret']['LinUCB+OCO']:.4f}")
    print(f"  Training Time: {metrics['Training Time']['LinUCB+OCO']:.2f} s")
    print()
    
    print("=" * 80)
    print("All graphs saved to results/ directory")
    print("=" * 80)


if __name__ == "__main__":
    # Run complete experiment pipeline
    # Dataset path: default to data/ml-100k/ as per project structure
    # For faster runs during development, you can set simulation_rounds=3000 or 5000
    run_complete_experiment(
        data_dir="data/ml-100k",
        k=10,
        simulation_rounds=3000,  # limit rounds for reasonable runtime
        alpha=0.5,
        lambda_var=0.1,
        oco_eta0=0.5,
        random_state=42,
    )
