
import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


def predict_waste(input_data):
        # Validate input values
    if input_data["students_present"] <= 0:
        raise ValueError("Students present must be greater than zero.")

    if input_data["quantity_prepared_kg"] <= 0:
        raise ValueError("Quantity prepared must be greater than zero.")

    if input_data["temperature_c"] < 0:
        raise ValueError("Temperature cannot be negative.")

    if input_data["previous_day_waste_kg"] < 0:
        raise ValueError("Previous day waste cannot be negative.")

    if input_data["previous_day_waste_kg"] > input_data["quantity_prepared_kg"]:
        raise ValueError("Previous day waste cannot exceed food prepared.")

    # Load the trained model
    model = joblib.load(MODEL_PATH)

    # Convert input into a DataFrame
    input_df = pd.DataFrame([input_data])

    # Predict food waste
    prediction = model.predict(input_df)

    return round(float(prediction[0]), 2)


# Test prediction when this file is run directly
if __name__ == "__main__":

    sample = {
        "day_of_week": "Monday",
        "meal_type": "Lunch",
        "menu_type": "Rice-based",
        "students_present": 350,
        "quantity_prepared_kg": 120,
        "temperature_c": 30,
        "previous_day_waste_kg": 8
    }

    result = predict_waste(sample)

    print("Predicted food waste:", result, "kg")
