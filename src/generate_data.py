
import pandas as pd
import numpy as np

# Generate the same random data every time
np.random.seed(42)

# Number of records
n = 600

# Create input features
data = {
    "day_of_week": np.random.choice(
        ["Monday", "Tuesday", "Wednesday", "Thursday",
         "Friday", "Saturday", "Sunday"], n
    ),

    "meal_type": np.random.choice(
        ["Breakfast", "Lunch", "Dinner"], n
    ),

    "menu_type": np.random.choice(
        ["Rice-based", "Roti-based", "Mixed", "Special"], n
    ),

    "students_present": np.random.randint(180, 501, n),

    "quantity_prepared_kg": np.random.uniform(50, 180, n),

    "temperature_c": np.random.uniform(20, 40, n),

    "previous_day_waste_kg": np.random.uniform(1, 20, n)
}

# Convert the data into a DataFrame
df = pd.DataFrame(data)

# Calculate sample food waste
waste = (
    0.08 * df["quantity_prepared_kg"]
    + 0.015 * df["students_present"]
    - 0.2 * df["previous_day_waste_kg"]
    + np.random.normal(0, 3, n)
)

# Keep waste between 0.5 kg and the quantity prepared
df["waste_kg"] = np.clip(
    waste, 0.5, df["quantity_prepared_kg"]
)

# Save the dataset
df.to_csv("data/sample_food_waste.csv", index=False)

print("Dataset created successfully!")
print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:", df.shape)
