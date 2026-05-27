# Machine Learning Foundations & Projects

Welcome to my Machine Learning repository! This workspace contains practical implementations of various regression and classification algorithms across different domains. I created this repository not just to store code, but to serve as a comprehensive revision guide for the mathematical intuitions and core concepts behind these models.

## 🧠 Algorithm Revision Cheat Sheet

### 1. Logistic Regression (Classification)
Used for binary classification. It transforms a linear regression output into a probability score between 0 and 1 using the Sigmoid activation function to squash the straight line into an S-shaped curve.
* **Sigmoid Function:** $g(z) = \frac{1}{1 + e^{-z}}$ where $z = \theta_0 + \theta_1 x_1$
* **Cost Function:** Instead of Mean Squared Error, it uses **Log Loss (Binary Cross-Entropy)** to penalize confident wrong predictions.
* **Key Concept:** A threshold (usually 0.5) is used. If $h_\theta(x) \geq 0.5$, predict Class 1; else, predict Class 0.

### 2. K-Nearest Neighbors (KNN)
A distance-based algorithm that can be used for both classification and regression. It does not "learn" an explicit model but relies entirely on the training data during inference.
* **How it works:** Calculates the **Euclidean Distance** between the new data point and all existing points, sorts them, and selects the top $K$ neighbors.
* **Classification vs. Regression:** Uses a *majority vote* for classification and the *mean* of the neighbors for regression.
* **Important Rules:** * Always perform **Feature Scaling** (like `StandardScaler`) because it relies on distance calculations.
  * $K$ should ideally be an odd number to prevent voting ties.

### 3. Naive Bayes 
A probabilistic classifier based on **Bayes' Theorem**. It is called "naive" because it assumes that all input features are strictly independent of each other.
* **Bayes' Theorem:** $P(A|B) = \frac{P(B|A)P(A)}{P(B)}$
* **Use Case:** Highly efficient for text classification and works well when dealing with probability distributions (e.g., Gaussian Naive Bayes for continuous data).

### 4. Decision Trees
A tree-structured model that splits data into branches to make decisions, aiming for "pure" leaf nodes.
* **Entropy:** Measures the impurity or randomness in the data. The goal is to minimize this.
  * Formula: $H(S) = -p_+ \log_2(p_+) - p_- \log_2(p_-)$
* **Information Gain:** Measures the reduction in Entropy after splitting a dataset on a specific feature. The feature with the highest Information Gain is chosen as the **Root Node**.
* **Key Concept:** Highly interpretable but prone to overfitting if the maximum depth isn't restricted.

### 5. Support Vector Machines (SVM)
Finds the optimal **Hyperplane** that distinctly classifies data points while maximizing the **Margin** (the distance between the hyperplane and the nearest data points from either class).
* **Support Vectors:** The specific data points that lie closest to the hyperplane and directly influence its position.
* **Kernel Trick:** When data is not linearly separable in a 2D space, SVM uses Kernels (like the **RBF Kernel**) to project the data into a higher-dimensional space where a straight separating hyperplane *can* be drawn.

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

1. **Titanic-Survival-Prediction:** A benchmark classification project predicting passenger survival using Logistic Regression, KNN, Naive Bayes, Decision Trees, and SVM.
2. **Heart-Disease-Prediction:** Evaluating patient data to predict the risk of heart disease. Heavily relies on optimizing the Recall score to avoid False Negatives.
3. **Insurance-Cost-Prediction:** A regression project predicting medical insurance costs based on patient demographics and lifestyle factors.
4. **Ford-Price-Prediction:** Estimating the secondary market price of Ford vehicles using historical data and regression techniques.

---

## 🚀 Future Roadmap
* Wrap these predictive models in a **MERN stack** frontend using `joblib` and a Python API to allow real-time browser inference.