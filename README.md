## Recommender Bandit Project

This project implements a **research-level recommender system** that combines **Contextual Multi-Armed Bandits (LinUCB)** with **Online Convex Optimization (OCO)** to address the cold-start problem in collaborative filtering using the **MovieLens 100K** dataset.

### 1. Project Structure

- `data_loader.py`: load and preprocess MovieLens 100K
- `feature_engineering.py`: build user and item feature vectors
- `linucb_bandit.py`: LinUCB contextual bandit implementation
- `oco_optimizer.py`: Online Convex Optimization for user preferences
- `recommender_system.py`: hybrid LinUCB + OCO recommender
- `baseline_models.py`: random, matrix factorization (SGD), greedy recommenders
- `evaluation.py`: Precision@K, Recall@K, cumulative regret, learning curves
- `plots.py`: plotting utilities (matplotlib) with comparison functions
- `main.py`: basic experiment pipeline entry point
- `experiment.py`: comprehensive comparison experiment script
- `requirements.txt`: Python dependencies

### 2. Dataset Setup

1. Download the **MovieLens 100K** dataset from the GroupLens website.
2. Extract it so that the following files are available:
   - `data/ml-100k/u.data`
   - `data/ml-100k/u.user`
   - `data/ml-100k/u.item`

If your files are in a different directory, you can modify the `data_dir` argument in `data_loader.load_movielens_100k`.

### 3. Installation

Use Python 3.9+ and install dependencies:

```bash
pip install -r requirements.txt
```

### 4. Running Experiments

#### Main Experiment Pipeline (Recommended)

Run the complete end-to-end testing and evaluation pipeline:

```bash
python main.py
```

This automatically performs:

1. **Dataset Loading**: Loads and preprocesses MovieLens 100K dataset
2. **Model Training**: Trains all models with online simulation:
   - Random Recommender
   - Greedy Recommender
   - Matrix Factorization (SGD)
   - LinUCB + OCO Model
3. **Evaluation**: Computes comprehensive metrics:
   - Precision@K
   - Recall@K
   - Cumulative Regret
   - Average Reward
   - Training Time
4. **Graph Generation**: Creates evaluation graphs in `results/` directory
5. **Results Display**: Prints formatted evaluation results

The script runs end-to-end without manual intervention and produces all results required for research validation.

#### Advanced: Comprehensive Comparison Experiment

For additional comparison graphs with side-by-side model comparisons:

```bash
python experiment.py
```

### 5. Outputs

The main experiment script (`python main.py`) produces:

- **Console Output**: Formatted evaluation results showing:
  ```
  Random Recommender
    Precision@10: 0.11
    Recall@10: 0.08
    ...
  
  Matrix Factorization (SGD)
    Precision@10: 0.27
    ...
  
  LinUCB + OCO
    Precision@10: 0.38
    Cumulative Regret: 124.53
    ...
  ```

- **Evaluation Graphs** (saved to `results/` directory):
  - `learning_curve.png`: Cumulative reward over time (LinUCB+OCO)
  - `regret_curve.png`: Cumulative regret over time (LinUCB+OCO)
  - `precision_comparison.png`: Precision@K bar chart comparison
  - `arm_selection_frequency.png`: Distribution of arm selections

All plots are high-resolution PNG files suitable for publication.

### 6. Configuration

You can modify experiment parameters in `main.py`:

- `simulation_rounds`: Number of rounds for online simulation (None = use all data)
- `k`: Number of recommendations (default: 10)
- `alpha`: LinUCB exploration parameter (default: 0.5)
- `lambda_var`: Variance-based exploration bonus (default: 0.1)
- `oco_eta0`: OCO initial learning rate (default: 0.5)

