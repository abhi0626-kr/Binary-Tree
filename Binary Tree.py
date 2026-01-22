import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
import matplotlib.pyplot as plt

np.random.seed(0)

# ---------------- REGRESSION ----------------
# Regression dataset (y = 2*x + noise)
X_reg = np.linspace(0, 10, 200).reshape(-1, 1)
y_reg = 2 * X_reg.ravel() + np.random.normal(scale=2.0, size=X_reg.shape[0])

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2)

reg = DecisionTreeRegressor(max_depth=4)
reg.fit(Xr_train, yr_train)

yr_pred = reg.predict(Xr_test)

print("Regression MSE:", mean_squared_error(yr_test, yr_pred))


# ---------------- CLASSIFICATION ----------------
from sklearn.datasets import make_classification

X_clf, y_clf = make_classification(
    n_samples=300, n_features=2,
    n_informative=2, n_redundant=0,
    random_state=1
)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_clf, y_clf, test_size=0.25)

clf = DecisionTreeClassifier(max_depth=4)
clf.fit(Xc_train, yc_train)

yc_pred = clf.predict(Xc_test)

print("\nClassification Accuracy:", accuracy_score(yc_test, yc_pred))
print("\nClassification Report:\n", classification_report(yc_test, yc_pred))


# ---------------- TREE VISUALIZATION ----------------
plt.figure(figsize=(12, 6))
plot_tree(clf, feature_names=["f1", "f2"],
          class_names=["0", "1"],
          filled=True, rounded=True)
plt.title("Decision Tree (Classification)")
plt.show()
