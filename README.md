# **0/1 Knapsack Problem Solver: XGBoost vs. Bat Algorithm**

This repository provides a comparative study and implementation for solving the classic **0/1 Knapsack Problem** using two distinct paradigms in Computer Science and Artificial Intelligence:

1. **Machine Learning Approach:** A Supervised Learning model utilizing `XGBoost` (wrapped in a `MultiOutputClassifier`) to predict optimal item selection based on historical solutions.
2. **Metaheuristic Optimization Approach:** A nature-inspired `Bat Algorithm (BA)` that searches for global optima using simulated echolocation of bats.

The system trains on a dataset containing 9,879 prepared samples of knapsack scenarios with 5 items. The project demonstrates how metaheuristic searches can drastically outperform standard discriminative ML classifiers on exact optimization problems, achieving near-perfect selection metrics.

---

## **Performance Comparison**

Below is a summary of the training and evaluation results obtained from testing both models on the dataset:

| Approach / Model | Algorithm Type | Accuracy | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | Supervised Machine Learning (Multi-output) | **86.40%** | `n_estimators=200`, `learning_rate=0.1`, `max_depth=6` |
| **Bat Algorithm** | Metaheuristic Swarm Intelligence | **98.49%** | `num_bats=30`, `num_iterations=50` |

---

## **Key Features**

* **Dataset Parsing & Engineering:** Extracts custom tabular configurations (Weights, Prices, Capacity, Optimal Picks) and computes price-to-weight ratios as engineered feature indicators.
* **Multi-Output Classification:** Trains an XGBoost classifier capable of outputting a binary vector corresponding to whether each item is selected.
* **Discretized Bat Algorithm:** Standard continuous Bat Algorithm adapted to binary state-space mapping via a sigmoid function transfer strategy.

---

## **How the Bat Algorithm Works (Binary Conversion)**

Because the classic 0/1 Knapsack problem is discrete (each item is either picked `1` or not `0`), we adapt the Bat Algorithm's continuous velocity update to a binary search space using a **Sigmoid Transfer Function**:

```python
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# In each iteration:
S = sigmoid(velocities[i])
new_position = np.array([1 if random.random() < s else 0 for s in S])
