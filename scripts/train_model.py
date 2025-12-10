import os
import sys
import librosa 
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.predict import extract_features

DATASET_PATH = "data/" # Folder containing genre subfolders
MODEL_SAVE_PATH = "models/svm_model.pkl"
ENCODER_SAVE_PATH = "models/label_encoder.pkl"
SCALER_SAVE_PATH = "models/scaler.pkl"

def load_dataset():
    """
    Loads all mp3 files from the dataset folder and extracts features.
    """
    x = [] # Features vector
    y = [] # Genre labels

    genres = os.listdir(DATASET_PATH)
    for genre in genres:
        genre_path = os.path.join(DATASET_PATH, genre)

        if not os.path.isdir(genre_path):
            continue # skipping non-folder files

        for file in os.listdir(genre_path):
            if file.endswith(".mp3"):
                file_path = os.path.join(genre_path, file)
                features = extract_features(file_path)

                if features is not None:
                    x.append(features)
                    y.append(genre)

    return np.array(x), np.array(y)


def train_svm():
    """
    Trains an SVM model on extracted music features.
    """
    print("Loading dataset...")
    X, y = load_dataset()

    if len(X) == 0:
        print("No data was found! Check your dataset path.")
        return
    
    print("Encoding Labels...")
    # Encode labels into numeric values
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("Splitting Data into Training/ Testing...")
    # Split data into training/testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size= 0.2, random_state=42)

    # Apply Standard Scaling (Feature Normalization)
    print("Normalizing Features")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Save the scaler so `predict.py` can use it
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved successfully!")

    # Train SVM model
    print("Training SVM model...")
    model = SVC(kernel="rbf", C=10, gamma='scale')
    model.fit(X_train, y_train)

    # Evaluate accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Save model and label encoder
    joblib.dump(model, MODEL_SAVE_PATH)
    joblib.dump(label_encoder, ENCODER_SAVE_PATH)
    joblib.dump(scaler, SCALER_SAVE_PATH)
    print("Model saved successfully!")
    
if __name__ == "__main__":
    train_svm()