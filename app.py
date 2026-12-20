import streamlit as st
import pandas as pd
import json

from pathlib import Path
from src.predict import predict_waste
# Page configuration
st.set_page_config(
    page_title="Smart Food Waste Prediction",
    page_icon="🍽️",
    layout="centered"
)

# Find the project folder
BASE_DIR = Path(__file__).resolve().parent

# Dataset location
DATA_PATH = BASE_DIR / "data" / "sample_food_waste.csv"

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

df = load_data()
# Dashboard heading
st.title("Smart Food Waste Analytics Dashboard")
# Display model performance
st.subheader("Model Performance")

metrics_path = BASE_DIR / "models" / "metrics.json"

if metrics_path.exists():
    with open(metrics_path, "r") as file:
        metrics = json.load(file)

    st.write("Best Model:", metrics["best_model"])

    results_df = pd.DataFrame(metrics["results"])
    results_df = results_df.sort_values(by="MAE")

    st.dataframe(results_df, use_container_width=True)

else:
    st.warning("Model metrics not found. Please train the model first.")

st.write(
    "Explore cafeteria food waste patterns "
    "and machine learning predictions."
)

st.divider()

# Calculate important statistics
total_records = len(df)

average_prepared = df["quantity_prepared_kg"].mean()

average_waste = df["waste_kg"].mean()

average_percentage = (
    df["waste_kg"].sum()
    / df["quantity_prepared_kg"].sum()
) * 100

# Display dashboard metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", total_records)

col2.metric(
    "Average Food Prepared",
    f"{average_prepared:.2f} kg"
)

col3.metric(
    "Average Food Waste",
    f"{average_waste:.2f} kg"
)

col4.metric(
    "Waste Percentage",
    f"{average_percentage:.2f}%"
)

st.divider()




# Application title
st.title("Smart Food Waste Prediction System")

st.write(
    "Predict the amount of food waste generated "
    "in a cafeteria using Machine Learning."
)

st.divider()


# Input section
st.subheader("Enter Cafeteria Details")


day = st.selectbox(
    "Day of the Week",
    ["Monday", "Tuesday", "Wednesday", "Thursday",
     "Friday", "Saturday", "Sunday"]
)


meal = st.selectbox(
    "Meal Type",
    ["Breakfast", "Lunch", "Dinner"]
)


menu = st.selectbox(
    "Menu Type",
    ["Rice-based", "Roti-based", "Mixed", "Special"]
)


students = st.number_input(
    "Number of Students Present",
    min_value=1,
    max_value=1000,
    value=350
)


quantity = st.number_input(
    "Quantity of Food Prepared (kg)",
    min_value=1.0,
    max_value=500.0,
    value=120.0
)


temperature = st.number_input(
    "Temperature (°C)",
    min_value=0.0,
    max_value=60.0,
    value=30.0
)


previous_waste = st.number_input(
    "Previous Day's Food Waste (kg)",
    min_value=0.0,
    max_value=200.0,
    value=8.0
)


st.divider()


# Prediction section
if st.button("Predict Food Waste"):

    input_data = {
        "day_of_week": day,
        "meal_type": meal,
        "menu_type": menu,
        "students_present": students,
        "quantity_prepared_kg": quantity,
        "temperature_c": temperature,
        "previous_day_waste_kg": previous_waste
    }

    try:

        prediction = predict_waste(input_data)

        st.success("Prediction completed!")

        st.metric(
            "Predicted Food Waste",
            str(prediction) + " kg"
        )

        percentage = (prediction / quantity) * 100

        st.write(
            "Estimated Waste Percentage:",
            round(percentage, 2),
            "%"
        )

    except FileNotFoundError:

        st.error(
            "Trained model not found. "
            "Please run src/train.py first."
        )
    except ValueError as e:

        st.error(f"Invalid input: {e}")

    except Exception as e:

        st.error(f"Prediction failed: {e}")

# Food waste by meal type
st.subheader("Average Food Waste by Meal Type")

meal_waste = (
    df.groupby("meal_type")["waste_kg"]
    .mean()
    .reset_index()
)

st.bar_chart(
    meal_waste,
    x="meal_type",
    y="waste_kg",
    x_label="Meal Type",
    y_label="Average Food Waste (kg)",
    use_container_width=True
)