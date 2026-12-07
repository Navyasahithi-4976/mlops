
import pandas as pd
import joblib
from pathlib import Path

from prefect import flow, task

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Task 1: Load dataset
@task
def load_data():
    df = pd.read_csv("set1_used_car_price.csv")
    print("Dataset loaded successfully")
    return df


# Task 2: Preprocess data
@task
def preprocess_data(df):
    X = df.drop("price_band", axis=1)
    y = df["price_band"]

    num_cols = [
        "vehicle_age_years",
        "kilometers_driven",
        "engine_cc"
    ]

    cat_cols = [
        "owner_type",
        "fuel_type",
        "transmission",
        "service_history"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return preprocessor, X_train, X_test, y_train, y_test


# Task 3: Train model
@task
def train_model(preprocessor, X_train, y_train):
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    print("Model trained successfully")
    return model


# Task 4: Evaluate model
@task
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)
    print(classification_report(y_test, predictions))

    return accuracy


# Task 5: Save model
@task
def save_model(model):
    Path("models").mkdir(exist_ok=True)

    joblib.dump(model, "models/prefect_model.pkl")

    print("Model saved successfully")


# Prefect workflow
@flow(name="Used Car Price Prediction Pipeline")
def ml_pipeline():
    df = load_data()

    preprocessor, X_train, X_test, y_train, y_test = preprocess_data(df)

    model = train_model(preprocessor, X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model)


if __name__ == "__main__":
    ml_pipeline()
