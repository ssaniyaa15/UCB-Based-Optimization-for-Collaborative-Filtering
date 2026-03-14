import os
from typing import Dict, List, Mapping

import matplotlib.pyplot as plt
import numpy as np


def ensure_output_dir(output_dir: str = "results") -> str:
    """
    Ensure output directory exists. Default is 'results' for research outputs.
    """
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_learning_curve(
    model_rewards: Mapping[str, List[float]],
    output_dir: str = "results",
) -> str:
    """
    Plot average reward over time (learning curves) for multiple models.

    Parameters
    ----------
    model_rewards : Mapping[str, List[float]]
        Mapping from model name to a sequence of cumulative rewards over time.
        The function converts cumulative rewards to per-step average reward.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(8, 5))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    linestyles = ["-", "--", "-.", ":", "-"]

    for idx, (model_name, cum_rewards) in enumerate(model_rewards.items()):
        if not cum_rewards:
            continue
        steps = np.arange(1, len(cum_rewards) + 1)
        cum_rewards_arr = np.asarray(cum_rewards, dtype=float)
        avg_rewards = cum_rewards_arr / steps  # running average reward

        plt.plot(
            steps,
            avg_rewards,
            label=model_name,
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2,
            alpha=0.85,
        )

    plt.xlabel("Interaction rounds")
    plt.ylabel("Average reward")
    plt.title("Learning Curve (Reward vs Time)")
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(output_dir, "learning_curve.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_regret_curve(
    model_regret: Mapping[str, List[float]],
    output_dir: str = "results",
) -> str:
    """
    Plot cumulative regret vs time for multiple models.

    Parameters
    ----------
    model_regret : Mapping[str, List[float]]
        Mapping from model name to cumulative regret sequence.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(8, 5))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    linestyles = ["-", "--", "-.", ":", "-"]

    for idx, (model_name, regrets) in enumerate(model_regret.items()):
        if not regrets:
            continue
        steps = np.arange(1, len(regrets) + 1)
        plt.plot(
            steps,
            regrets,
            label=model_name,
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2,
            alpha=0.85,
        )

    plt.xlabel("Interaction rounds")
    plt.ylabel("Cumulative regret")
    plt.title("Cumulative Regret vs Time")
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(output_dir, "regret_curve.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_precision_comparison(
    model_names: List[str],
    precisions: List[float],
    output_dir: str = "results",
) -> str:
    """
    Bar plot comparing Precision@K across models.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(6, 4))
    x = np.arange(len(model_names))
    plt.bar(x, precisions, tick_label=model_names)
    plt.xlabel("Model")
    plt.ylabel("Precision@10")
    plt.title("Precision@10 Comparison Across Models")
    path = os.path.join(output_dir, "precision_comparison.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def plot_arm_distribution(
    arm_selection_counts: Mapping[str, int],
    top_k: int = 10,
    output_dir: str = "results",
) -> str:
    """
    Plot bar chart of the top-K most frequently selected movie arms.

    Parameters
    ----------
    arm_selection_counts : Mapping[str, int]
        Mapping from movie identifier (ID or name) to selection count.
    top_k : int
        Number of top movies to display.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(8, 4))

    # Sort movies by count descending and take top_k
    sorted_items = sorted(arm_selection_counts.items(), key=lambda x: x[1], reverse=True)
    top_items = sorted_items[:top_k]
    if not top_items:
        # Nothing to plot
        plt.close()
        return os.path.join(output_dir, "arm_distribution.png")

    labels = [str(k) for k, _ in top_items]
    counts = [v for _, v in top_items]

    x = np.arange(len(labels))
    plt.bar(x, counts)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.xlabel("Movie ID")
    plt.ylabel("Number of selections")
    plt.title("Top Recommended Movies by Bandit Algorithm")
    plt.tight_layout()

    path = os.path.join(output_dir, "arm_distribution.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_comparison_learning_curves(
    model_data: Dict[str, List[float]],
    output_dir: str = "results",
    title: str = "Learning Curves Comparison",
) -> str:
    """
    Plot learning curves (cumulative rewards) for multiple models on the same graph.
    
    Parameters
    ----------
    model_data : Dict[str, List[float]]
        Dictionary mapping model names to their cumulative reward sequences.
    output_dir : str
        Output directory for saving the plot.
    title : str
        Plot title.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    linestyles = ['-', '--', '-.', ':', '-']
    
    for idx, (model_name, rewards) in enumerate(model_data.items()):
        if len(rewards) == 0:
            continue
        steps = np.arange(1, len(rewards) + 1)
        plt.plot(
            steps,
            rewards,
            label=model_name,
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2,
            alpha=0.8,
        )
    
    plt.xlabel("Interaction", fontsize=12)
    plt.ylabel("Cumulative Reward", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    path = os.path.join(output_dir, "comparison_learning_curves.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_comparison_regret(
    model_data: Dict[str, List[float]],
    output_dir: str = "results",
    title: str = "Regret Comparison",
) -> str:
    """
    Plot cumulative regret for multiple models on the same graph.
    
    Parameters
    ----------
    model_data : Dict[str, List[float]]
        Dictionary mapping model names to their cumulative regret sequences.
    output_dir : str
        Output directory for saving the plot.
    title : str
        Plot title.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    linestyles = ['-', '--', '-.', ':', '-']
    
    for idx, (model_name, regret) in enumerate(model_data.items()):
        if len(regret) == 0:
            continue
        steps = np.arange(1, len(regret) + 1)
        plt.plot(
            steps,
            regret,
            label=model_name,
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2,
            alpha=0.8,
        )
    
    plt.xlabel("Interaction", fontsize=12)
    plt.ylabel("Cumulative Regret", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    path = os.path.join(output_dir, "comparison_regret.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_comprehensive_comparison(
    model_names: List[str],
    precisions: List[float],
    recalls: List[float],
    output_dir: str = "results",
) -> str:
    """
    Create a comprehensive comparison plot with Precision@K and Recall@K side by side.
    """
    output_dir = ensure_output_dir(output_dir)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    x = np.arange(len(model_names))
    width = 0.35
    
    # Precision@K
    bars1 = ax1.bar(x, precisions, width, label='Precision@K', color='#2ca02c', alpha=0.8)
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Precision@K', fontsize=12)
    ax1.set_title('Precision@K Comparison', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Recall@K
    bars2 = ax2.bar(x, recalls, width, label='Recall@K', color='#1f77b4', alpha=0.8)
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Recall@K', fontsize=12)
    ax2.set_title('Recall@K Comparison', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "comprehensive_comparison.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_metrics_over_time(
    model_data: Dict[str, Dict[str, List[float]]],
    metric_name: str,
    output_dir: str = "results",
) -> str:
    """
    Plot a specific metric over time for multiple models.
    
    Parameters
    ----------
    model_data : Dict[str, Dict[str, List[float]]]
        Nested dictionary: model_name -> metric_name -> values
    metric_name : str
        Name of the metric to plot (e.g., 'rewards', 'regret')
    output_dir : str
        Output directory for saving the plot.
    """
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    linestyles = ['-', '--', '-.', ':', '-']
    
    for idx, (model_name, metrics) in enumerate(model_data.items()):
        if metric_name not in metrics or len(metrics[metric_name]) == 0:
            continue
        values = metrics[metric_name]
        steps = np.arange(1, len(values) + 1)
        plt.plot(
            steps,
            values,
            label=model_name,
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2,
            alpha=0.8,
        )
    
    plt.xlabel("Interaction", fontsize=12)
    plt.ylabel(metric_name.replace('_', ' ').title(), fontsize=12)
    plt.title(f"{metric_name.replace('_', ' ').title()} Over Time", fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename = f"comparison_{metric_name.lower()}.png"
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=300)
    plt.close()
    return path

