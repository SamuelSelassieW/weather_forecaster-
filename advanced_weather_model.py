import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
import os

warnings.filterwarnings('ignore')


def evaluation_matrices(y_true, y_pred, class_names=None):
    accuracy = accuracy_score(y_true, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    return accuracy


def load_and_preprocess_data(data):
    """Load and preprocess the weather data."""
    if isinstance(data, str):
        if not os.path.exists(data):
            raise FileNotFoundError(f"File not found: {data}")
        weather_data = pd.read_csv(data)
    else:
        weather_data = data.copy()

    # Convert datetime
    if 'Date/Time' in weather_data.columns:
        weather_data['Date/Time'] = pd.to_datetime(weather_data['Date/Time'], errors='coerce')
        weather_data['Day'] = weather_data['Date/Time'].dt.day
        weather_data['Month'] = weather_data['Date/Time'].dt.month
        weather_data['Year'] = weather_data['Date/Time'].dt.year
        weather_data = weather_data.drop(columns=['Date/Time', 'Year'], errors='ignore')

    # Shuffle data if big
    if len(weather_data) > 10:
        weather_data = weather_data.sample(frac=1).reset_index(drop=True)

    # Normalize weather labels
    mapping = {
        'Sunny': 'Clear', 'Clear': 'Clear', 'Mostly Sunny': 'Clear', 'Mainly Clear': 'Clear',
        'Cloudy': 'Cloudy', 'Partly Cloudy': 'Cloudy', 'Mostly Cloudy': 'Cloudy',
        'Rain': 'Rain', 'Heavy Rain': 'Rain', 'Light Rain': 'Rain', 'Freezing Rain': 'Rain',
        'Rain,Fog': 'Rain', 'Rain Showers': 'Rain', 'Thunderstorms,Heavy Rain Showers': 'Rain',
        'Thunderstorms,Rain Showers': 'Rain', 'Thunderstorms,Rain': 'Rain',
        'Thunderstorms,Rain Showers,Fog': 'Rain', 'Rain,Snow': 'Rain', 'Rain,Haze': 'Rain',
        'Freezing Rain,Fog': 'Rain', 'Freezing Rain,Haze': 'Rain', 'Rain,Snow,Ice Pellets': 'Rain',
        'Freezing Rain,Ice Pellets,Fog': 'Rain', 'Freezing Rain,Snow Grains': 'Rain',
        'Moderate Rain,Fog': 'Rain', 'Rain Showers,Fog': 'Rain', 'Rain Showers,Snow Showers': 'Rain',
        'Rain,Ice Pellets': 'Rain', 'Rain,Snow Grains': 'Rain', 'Rain,Snow,Fog': 'Rain',
        'Thunderstorms': 'Rain', 'Thunderstorms,Moderate Rain Showers,Fog': 'Rain',
        'Thunderstorms,Rain,Fog': 'Rain',
        'Drizzle': 'Drizzle', 'Drizzle,Fog': 'Drizzle', 'Drizzle,Ice Pellets,Fog': 'Drizzle',
        'Freezing Drizzle': 'Drizzle', 'Freezing Drizzle,Snow': 'Drizzle', 'Freezing Drizzle,Fog': 'Drizzle',
        'Freezing Drizzle,Haze': 'Drizzle', 'Drizzle,Snow': 'Drizzle', 'Drizzle,Snow,Fog': 'Drizzle',
        'Snow': 'Snow', 'Snow Showers': 'Snow', 'Snow,Fog': 'Snow', 'Snow,Haze': 'Snow',
        'Snow,Blowing Snow': 'Snow', 'Snow,Ice Pellets': 'Snow', 'Snow Showers,Fog': 'Snow',
        'Moderate Snow': 'Snow', 'Moderate Snow,Blowing Snow': 'Snow', 'Snow Pellets': 'Snow',
        'Fog': 'Fog', 'Mist': 'Fog', 'Haze': 'Fog', 'Freezing Fog': 'Fog'
    }
    if 'Weather' in weather_data.columns:
        weather_data['Weather'] = weather_data['Weather'].map(mapping)

    # Season extraction
    def month_to_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    if 'Month' in weather_data.columns:
        weather_data['Season'] = weather_data['Month'].apply(month_to_season)

    # Feature engineering
    if 'Visibility_km' in weather_data.columns:
        weather_data['visibility_risk'] = 1 / (weather_data['Visibility_km'] + 1e-3)
    if {'Temp_C', 'Dew Point Temp_C'}.issubset(weather_data.columns):
        weather_data['temp_spread'] = weather_data['Temp_C'] - weather_data['Dew Point Temp_C']
    if 'Rel Hum_%' in weather_data.columns:
        weather_data['humidity_ratio'] = weather_data['Rel Hum_%'] / 100
    if {'Temp_C', 'Wind Speed_km/h'}.issubset(weather_data.columns):
        weather_data['wind_chill'] = weather_data['Temp_C'] - (weather_data['Wind Speed_km/h'] * 0.1)
        weather_data['temp_wind_interaction'] = weather_data['Temp_C'] * weather_data['Wind Speed_km/h']
    if 'Press_kPa' in weather_data.columns:
        weather_data['press_diff'] = weather_data['Press_kPa'] - weather_data['Press_kPa'].mean()
        if 'Visibility_km' in weather_data.columns:
            weather_data['press_vis_ratio'] = weather_data['Press_kPa'] / (weather_data['Visibility_km'] + 1e-3)

    weather_data = weather_data.drop(columns=['Dew Point Temp_C', 'Rel Hum_%', 'temp_spread'], errors='ignore')

    for col in ['press_vis_ratio', 'temp_wind_interaction', 'Press_kPa']:
        if col in weather_data.columns:
            weather_data[col] = weather_data[col].round()

    return weather_data


def align_features(df, trained_columns):
    for col in trained_columns:
        if col not in df.columns:
            df[col] = 0
    return df[trained_columns]


def encode_features(weather_data):
    le_simple = LabelEncoder()
    if "Weather" in weather_data.columns:
        weather_data["Weather"] = le_simple.fit_transform(weather_data["Weather"])

    if 'Season' in weather_data.columns:
        weather_data = pd.get_dummies(weather_data, columns=['Season'], drop_first=False)
        for col in ["Season_Autumn", "Season_Spring", "Season_Summer", "Season_Winter"]:
            if col not in weather_data.columns:
                weather_data[col] = 0
        weather_data = weather_data.reindex(sorted(weather_data.columns), axis=1)

    return weather_data, le_simple


def predict_weather(new_data, model_path='advanced_weather_prediction_model.pkl',
                    encoder_path='label_encoder.pkl', selector_path='feature_selector.pkl'):
    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    selector = joblib.load(selector_path)

    processed_data = load_and_preprocess_data(new_data)
    processed_data, _ = encode_features(processed_data)

    X = processed_data.drop("Weather", axis=1, errors="ignore")
    X = align_features(X, selector.feature_names_in_)
    X_selected = selector.transform(X)
    predictions = model.predict(X_selected)
    predicted_labels = encoder.inverse_transform(predictions)
    return predicted_labels


def main():
    data_path = r"C:\Users\DELL\Desktop\New folder\weather_model\Weather_Data.csv"
    data = load_and_preprocess_data(data_path)
    data, le = encode_features(data)

    X = data.drop("Weather", axis=1)
    y = data["Weather"]

    selector = SelectKBest(score_func=f_classif, k="all")
    X_selected = selector.fit_transform(X, y)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=200, random_state=42)
    svc = SVC(probability=True, random_state=42)
    lr = LogisticRegression(max_iter=500, random_state=42)
    xgb_clf = xgb.XGBClassifier(eval_metric="mlogloss", random_state=42)
    lgb_clf = lgb.LGBMClassifier(random_state=42)

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb), ("svc", svc), ("lr", lr), ("xgb", xgb_clf), ("lgb", lgb_clf)],
        voting="soft"
    )

    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    print("Training the ensemble model...")
    ensemble.fit(X_train, y_train)

    y_pred = ensemble.predict(X_test)
    evaluation_matrices(y_test, y_pred, class_names=le.classes_)

    joblib.dump(ensemble, "advanced_weather_prediction_model.pkl")
    joblib.dump(le, "label_encoder.pkl")
    joblib.dump(selector, "feature_selector.pkl")
    print("Model training complete and saved!")


if __name__ == "__main__":
    main()
