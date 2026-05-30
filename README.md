# Machine Learning Foundations & Projects

Welcome to my Machine Learning repository! This workspace contains practical implementations of various algorithms across different domains, strictly categorized into supervised and unsupervised learning pipelines. I created this repository not just to store code, but to serve as a comprehensive revision guide for the mathematical intuitions and core concepts behind these models.

---

## 🧠 Algorithm Revision Cheat Sheet

### Part 1: Supervised Learning (Classification & Regression)

#### 1. Logistic Regression (Classification)
Used for binary classification. It transforms a linear regression output into a probability score between 0 and 1 using the Sigmoid activation function to squash the straight line into an S-shaped curve.
* **Sigmoid Function:** $g(z) = \frac{1}{1 + e^{-z}}$ where $z = \theta_0 + \theta_1 x_1$
* **Cost Function:** Instead of Mean Squared Error, it uses **Log Loss (Binary Cross-Entropy)** to penalize confident wrong predictions.
* **Key Concept:** A threshold (usually 0.5) is used. If $h_\theta(x) \geq 0.5$, predict Class 1; else, predict Class 0.

#### 2. K-Nearest Neighbors (KNN)
A distance-based algorithm that can be used for both classification and regression. It does not "learn" an explicit model but relies entirely on the training data during inference.
* **How it works:** Calculates the **Euclidean Distance** between the new data point and all existing points, sorts them, and selects the top $K$ neighbors.
* **Important Rules:** * Always perform **Feature Scaling** (like `StandardScaler`) because it relies on distance calculations.
  * $K$ should ideally be an odd number to prevent voting ties.

#### 3. Naive Bayes 
A probabilistic classifier based on **Bayes' Theorem**. It is called "naive" because it assumes that all input features are strictly independent of each other.
* **Bayes' Theorem:** $P(A|B) = \frac{P(B|A)P(A)}{P(B)}$
* **Use Case:** Highly efficient for text classification and works well when dealing with probability distributions (e.g., Gaussian Naive Bayes for continuous data).

#### 4. Decision Trees
A tree-structured model that splits data into branches to make decisions, aiming for "pure" leaf nodes.
* **Entropy:** Measures the impurity or randomness in the data. The goal is to minimize this.
  * Formula: $H(S) = -p_+ \log_2(p_+) - p_- \log_2(p_-)$
* **Information Gain:** Measures the reduction in Entropy after splitting a dataset on a specific feature. The feature with the highest Information Gain is chosen as the **Root Node**.

#### 5. Support Vector Machines (SVM)
Finds the optimal **Hyperplane** that distinctly classifies data points while maximizing the **Margin** (the distance between the hyperplane and the nearest data points from either class).
* **Kernel Trick:** When data is not linearly separable in a 2D space, SVM uses Kernels (like the **RBF Kernel**) to project the data into a higher-dimensional space where a straight separating hyperplane *can* be drawn.

#### 6. Ensemble Learning
Combines multiple "weak learners" to create one robust, generalized model.
* **Bagging (Bootstrap Aggregating):** Builds multiple independent models (like Decision Trees in a **Random Forest**) on random subsets of data and averages their predictions. Fixes **Overfitting** (High Variance).
* **Boosting:** Builds models sequentially, where each new model focuses on correcting the errors (residuals) of the previous one (e.g., **XGBoost**, **AdaBoost**, **Gradient Boosting**). Fixes **Underfitting** (High Bias).
* **Stacking:** Uses the predictions of several base models as inputs to train a new "meta-model" (like KNN or Logistic Regression) to make the final prediction.

#### 7. Model Tuning & Validation
* **Cross-Validation (K-Fold):** Splits the training data into $K$ subsets, training the model $K$ times on different combinations of folds to ensure the model generalizes well to unseen data.
* **Hyperparameter Tuning:** Using `GridSearchCV` or `RandomizedSearchCV` to systematically test different parameter combinations (e.g., checking different $K$ values for KNN or depths for Decision Trees) to find the absolute best model configuration.

---

### Part 2: Unsupervised Learning (Clustering & Dimensionality Reduction)

#### 1. K-Means Clustering
A centroid-based clustering algorithm that groups similar, unlabeled data points together.
* **How it works:** You define $K$ (number of clusters). It initializes random center points, assigns data points to the nearest center based on distance, and iteratively shifts the centers until they stabilize.
* **The Elbow Method:** Used to find the optimal $K$ value by plotting the Within-Cluster Sum of Squares (WCSS/Inertia). The "elbow" of the curve indicates the best number of clusters.

#### 2. DBSCAN (Density-Based Spatial Clustering)
Unlike K-Means, DBSCAN groups points based on how densely packed they are.
* **Why use it?** K-Means struggles severely with non-circular or irregularly shaped data distributions. DBSCAN effortlessly clusters weird, curved shapes (like the Make Moons dataset) and automatically detects outliers/noise.
* **Key Parameters:** Requires an epsilon distance (`eps`) radius and a minimum number of samples (`min_samples`) to form a valid cluster.

#### 3. PCA (Principal Component Analysis)
A feature extraction technique used for **Dimensionality Reduction**. 
* **How it works:** Uses Eigen decomposition to find new lines (Principal Components) that capture the maximum variance in the data. It allows you to squash high-dimensional data (e.g., 50 features) down to a lower dimension (e.g., 2 or 3 features) while retaining the most critical information, preventing the "Curse of Dimensionality."

---

## 📊 Model Evaluation Metrics

When comparing models (especially in imbalanced datasets), accuracy isn't always enough. We rely on the **Confusion Matrix**:

* **True Positives (TP) / True Negatives (TN):** Correct predictions.
* **False Positives (FP):** Type I Error (Predicted Yes, actually No).
* **False Negatives (FN):** Type II Error (Predicted No, actually Yes).

### The Core Metrics:
* **Accuracy:** Overall correct predictions over total predictions. Best for balanced datasets.
* **Precision:** $\frac{TP}{TP + FP}$. Out of all the *predicted* positives, how many were actually positive? **Use when False Positives are costly** (e.g., Spam Detection).
* **Recall:** $\frac{TP}{TP + FN}$. Out of all the *actual* positives, how many did we correctly predict? **Use when False Negatives are costly** (e.g., Disease Detection).
* **F1-Score:** The harmonic mean of Precision and Recall: $2 \times \frac{Precision \times Recall}{Precision + Recall}$. Used when you need a balance between the two.

---

## 📁 Project Directory

### 📈 Supervised Learning
* **Ensemble-Techniques:** Implementations of Random Forest, XGBoost, and Stacking Classifiers.
* **Model-Tuning:** Optimization pipelines utilizing `GridSearchCV` and `RandomizedSearchCV`.
* **Titanic-Survival-Prediction:** A benchmark classification project predicting passenger survival using Logistic Regression, KNN, Naive Bayes, Decision Trees, and SVM. *Upgraded with K-Fold Cross-Validation to prevent overfitting and ensure robust evaluation.*
* **Heart-Disease-Prediction:** Evaluating patient data to predict the risk of heart disease. Heavily relies on optimizing the Recall score to avoid False Negatives.
* **Insurance-Cost-Prediction:** A regression project predicting medical insurance costs based on patient demographics and lifestyle factors.
* **Ford-Price-Prediction:** Estimating the secondary market price of Ford vehicles using historical data and regression techniques.

### 🔍 Unsupervised Learning
* **Clustering-and-PCA:** Implementations of centroid-based clustering (K-Means), density-based clustering for non-circular data (DBSCAN), and feature extraction for high-dimensional datasets (PCA).

---

## 🚀 Future Roadmap
* Wrap these predictive models in a **MERN stack** frontend using `joblib` and a Python API to allow real-time browser inference.