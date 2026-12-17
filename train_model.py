

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_student_data.csv")

# 2. Separate input features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create the Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# 5. Train the model
model.fit(X_train, y_train)

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate the model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("MODEL EVALUATION RESULTS")
print("------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# 8. Save trained model
joblib.dump(model, "student_performance_model.pkl")

# 9. Save feature names for the app
joblib.dump(list(X.columns), "model_features.pkl")

print("\nModel trained and saved successfully!")
