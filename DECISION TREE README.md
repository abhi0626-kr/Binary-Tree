# Decision Tree

A simple and beginner-friendly Decision Tree implementation demonstrating classification and regression tasks.

## Overview

This script provides clear examples of **Decision Tree Classification** and **Decision Tree Regression** using real-world-like scenarios suitable for educational purposes.

## Features

### 1. Decision Tree Classification
Predicts student pass/fail outcomes based on:
- **StudyHours**: Number of hours studied (1-8)
- **Attendance**: Attendance percentage (40-95%)
- **Target**: Pass or Fail result

**Example Prediction**:
- Input: StudyHours=5, Attendance=75
- Output: "Pass" or "Fail"

### 2. Decision Tree Regression
Predicts exam marks based on study hours:
- **Input**: Study hours (1-8)
- **Target**: Exam marks (35-90)

**Example Prediction**:
- Input: 6 study hours
- Output: Predicted marks

### 3. Visualization
- Plots scatter points for actual data
- Overlays the decision tree regression line
- Displays relationship between study hours and marks

## Requirements

```
scikit-learn
pandas
numpy
matplotlib
```

## How to Run

```bash
python "DECISION TREE.py"
```

## Output

- Classification prediction for given input
- Regression prediction for study hours
- Visualization graph showing regression line and data points

## Key Concepts

- **Decision Tree Classifier**: Learns patterns to classify data into discrete categories
- **Decision Tree Regressor**: Learns patterns to predict continuous numerical values
- **Training**: Uses fit() method to learn from data
- **Prediction**: Uses predict() method to make predictions on new data

## Use Cases

- **Classification**: Student performance prediction
- **Regression**: Mark prediction based on study effort
- **Educational**: Understanding how decision trees make decisions
