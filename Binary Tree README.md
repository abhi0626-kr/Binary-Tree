# Binary Tree

This file demonstrates Decision Tree algorithms for both **Regression** and **Classification** tasks using scikit-learn.

## Overview

The script shows practical examples of how Decision Trees work for:
- **Regression**: Predicting continuous values
- **Classification**: Categorizing data into classes

## Features

### 1. Regression Example
- Generates synthetic regression data with a linear relationship (y = 2*x + noise)
- Trains a `DecisionTreeRegressor` with max_depth=4
- Evaluates performance using Mean Squared Error (MSE)
- Splits data into training (80%) and testing (20%) sets

### 2. Classification Example
- Creates a synthetic classification dataset with 300 samples and 2 features
- Trains a `DecisionTreeClassifier` with max_depth=4
- Evaluates performance using:
  - Accuracy Score
  - Classification Report (precision, recall, F1-score)
- Splits data into training (75%) and testing (25%) sets

### 3. Tree Visualization
- Visualizes the trained classification tree with:
  - Feature names (f1, f2)
  - Class names (0, 1)
  - Color-filled nodes and rounded corners

## Requirements

```
numpy
pandas
scikit-learn
matplotlib
```

## How to Run

```python
python "Binary Tree.py"
```

## Output

- Regression MSE value
- Classification accuracy score
- Detailed classification report
- Visual decision tree diagram

## Key Concepts

- **Decision Tree Regressor**: Predicts continuous output by learning tree-based rules
- **Decision Tree Classifier**: Predicts categorical output using binary splits
- **max_depth**: Controls tree complexity to prevent overfitting
- **train_test_split**: Divides data for training and evaluation
