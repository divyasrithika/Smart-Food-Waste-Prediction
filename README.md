# Smart Food Waste Prediction System

A machine learning-based application that predicts food waste in a cafeteria using student attendance, meal type, food quantity, temperature, and previous food waste.

The project combines machine learning with an interactive Streamlit dashboard to explore food waste patterns and estimate potential waste.

## Project Overview

Food waste is a common problem in cafeterias. Preparing the right quantity of food can help reduce unnecessary waste.

This project explores how machine learning models can estimate food waste based on cafeteria-related information.

## Features

- Synthetic cafeteria dataset generation
- Data preprocessing and feature encoding
- Training and comparison of multiple ML models
- Model evaluation using standard metrics
- Food waste prediction based on user inputs
- Interactive Streamlit dashboard
- Input validation and error handling

## Machine Learning Models

Three regression algorithms are implemented and compared:

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression

The model with the lowest Mean Absolute Error (MAE) is selected as the best-performing model.

## Model Evaluation

The models are evaluated using:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | R-squared Score |

The current experiment selected Linear Regression as the best model.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 2.42 | 2.93 | 0.61 |
| Random Forest | 2.45 | 2.94 | 0.61 |
| Decision Tree | 2.47 | 3.07 | 0.57 |

*These results are from the generated synthetic dataset and do not establish real-world prediction accuracy.*

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project Structure

```text
Smart-Food-Waste-Prediction/
│
├── data/
│   └── sample_food_waste.csv
│
├── models/
│   ├── best_model.joblib
│   └── metrics.json
│
├── src/
│   ├── generate_data.py
│   ├── train.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The model files are generated locally when the training script is executed and are excluded from Git.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/divyasrithika/Smart-Food-Waste-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Smart-Food-Waste-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install the required dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Project

### Step 1: Generate the dataset

```bash
python src/generate_data.py
```

### Step 2: Train and compare the models

```bash
python src/train.py
```

This trains the three regression models, evaluates their performance, and saves the best model and evaluation metrics.

### Step 3: Launch the Streamlit application

```bash
streamlit run app.py
```

The application provides an interactive dashboard where users can explore food waste statistics and make predictions.

## Dataset

The project uses a synthetic dataset containing 600 cafeteria records.

The dataset includes:

- Day of the week
- Meal type
- Menu type
- Number of students present
- Quantity of food prepared
- Temperature
- Previous day's food waste
- Food waste (target variable)



## Author

Divya Srithika

**GitHub:** https://github.com/divyasrithika