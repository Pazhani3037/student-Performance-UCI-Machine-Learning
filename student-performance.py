# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Step 2: Load dataset
df = pd.read_csv('/content/student-por.csv', delimiter=';')

# Step 3: Preprocess data
# Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# Features and target
X = df.drop('G3', axis=1)
y = df['G3']

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 6: Predict
predictions = model.predict(X_test)

# Step 7: Evaluate
print("R² Score:", r2_score(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))

# Step 8: Plot Results
plt.figure(figsize=(10,6))
plt.plot(y_test.values, label='Actual', marker='o')
plt.plot(predictions, label='Predicted', marker='x')
plt.title('Actual vs Predicted Final Grades (G3)')
plt.xlabel('Student Index')
plt.ylabel('Grade')
plt.legend()
plt.grid(True)
plt.show()