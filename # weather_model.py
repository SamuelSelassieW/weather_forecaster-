import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# ============================
# Load Data
# ============================
def load_data(file_path="weather.csv"):
    """
    Load weather dataset.
    Expected columns: Temp_C, Dew Point Temp_C, Rel Hum_%, Wind Speed_km/h,
                      Visibility_km, Press_kPa, Weather
    """
    return pd.read_csv(file_path)

# ============================
# Train Model
# ============================
def train_and_save_model():
    df = load_data()

    # Features (main weather measurements only)
    X = df[["Temp_C", "Dew Point Temp_C", "Rel Hum_%", 
            "Wind Speed_km/h", "Visibility_km", "Press_kPa"]]
    y = df["Weather"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model trained with accuracy: {acc:.2f}")

    # Save model & encoder
    joblib.dump(model, "simple_weather_model.pkl")
    print("Model saved as simple_weather_model.pkl")

if __name__ == "__main__":
    train_and_save_model()
