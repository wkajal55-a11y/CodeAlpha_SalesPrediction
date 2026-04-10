# 📊 Sales Prediction using Machine Learning

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Step 1: Dataset (Advertising data)
data = {
    'TV': [230, 44, 17, 151, 180, 8, 57, 120, 200, 90],
    'Radio': [37, 39, 45, 41, 10, 48, 32, 20, 25, 15],
    'Newspaper': [69, 45, 69, 58, 75, 20, 23, 30, 50, 10],
    'Sales': [22, 10, 9, 18, 20, 7, 12, 15, 21, 11]
}

df = pd.DataFrame(data)

print("Dataset:\n", df)

# Step 2: Features & target
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# Step 3: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Model
model = LinearRegression()

# Step 5: Train
model.fit(X_train, y_train)

# Step 6: Predict
y_pred = model.predict(X_test)

# Step 7: Error
error = mean_squared_error(y_test, y_pred)

print("\nPredicted Sales:", y_pred)
print("Actual Sales:", list(y_test))
print("\nMean Squared Error:", error)

# Step 8: Visualization
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Sales Prediction Graph")
plt.show()