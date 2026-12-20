
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "sample_food_waste.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# Separate input features and target
X = df.drop("waste_kg", axis=1)
y = df["waste_kg"]


# Identify categorical and numerical columns
categorical_columns = [
    "day_of_week",
    "meal_type",
    "menu_type"
]

numerical_columns = [
    "students_present",
    "quantity_prepared_kg",
    "temperature_c",
    "previous_day_waste_kg"
]


# Convert categorical values into numbers
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ],
    remainder="passthrough"
)


# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Define three machine learning models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=5, random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        random_state=42
    )
}


results = []
best_mae = float("inf")
best_model = None
best_model_name = ""


# Train and evaluate each model
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("\nModel:", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

    results.append({
        "model": name,
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2": round(float(r2), 2)
    })

    # Select model with lowest MAE
    if mae < best_mae:
        best_mae = mae
        best_model = pipeline
        best_model_name = name
# Display model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(by="MAE")

print("\nModel Comparison:")
print(results_df.to_string(index=False))

# Save the best model
joblib.dump(best_model, MODEL_PATH)

# Save evaluation results
with open(METRICS_PATH, "w") as file:
    json.dump({
        "best_model": best_model_name,
        "results": results
    }, file, indent=4)


print("\n--------------------------")
print("Training completed!")
print("Best model:", best_model_name)
print("Best MAE:", round(best_mae, 2))
print("Model saved successfully!")
