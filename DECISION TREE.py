# Simple Decision Tree Program for Students

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("----- DECISION TREE CLASSIFICATION -----")

# Create Dataset
data = {
    'StudyHours': [1,2,3,4,5,6,7,8],
    'Attendance': [40,50,60,70,80,85,90,95],
    'Result': ['Fail','Fail','Fail','Pass','Pass','Pass','Pass','Pass']
}

df = pd.DataFrame(data)

# Input and Output
X = df[['StudyHours','Attendance']]
y = df['Result']

# Create Model
clf = DecisionTreeClassifier()

# Train Model
clf.fit(X, y)

# Predict
print("Prediction for StudyHours=5 and Attendance=75 : ",
      clf.predict([[5,75]]))


print("\n----- DECISION TREE REGRESSION -----")

# Dataset
Xr = np.array([1,2,3,4,5,6,7,8]).reshape(-1,1)
yr = np.array([35,40,50,60,70,80,85,90])

# Create Model
reg = DecisionTreeRegressor()

# Train Model
reg.fit(Xr, yr)

# Predict
print("Predicted Marks for 6 Study Hours : ", reg.predict([[6]]))

# Graph
plt.scatter(Xr, yr)
plt.plot(Xr, reg.predict(Xr))
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Decision Tree Regression")
plt.show()
