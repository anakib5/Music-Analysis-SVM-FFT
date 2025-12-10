import librosa
import numpy as np
import os
import audioread
import joblib

# Load trained SVM model, label encoder, and scaler
MODEL_PATH = "models/svm_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
SCALER_PATH = "models/scaler.pkl"


if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH) and os.path.exists(SCALER_PATH):
    svm_model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    print("Error: Model, label encoder, or scaler not found!")

def extract_features(file_path, n_mfcc=13):
    """
    Extract various audio features from a given audio file.
    Returns a 1D numpy array containing the feature vector.
    """
    try:
        y, sr = librosa.load(file_path, sr=None)
        
        # -- 1. MFCCs --
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        
        # -- 2. Delta and Delta-Delta MFCC --
        mfcc_delta = librosa.feature.delta(mfccs)
        mfcc_delta_mean = np.mean(mfcc_delta, axis=1)
        mfcc_delta_std = np.std(mfcc_delta, axis=1)
        
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
        mfcc_delta2_mean = np.mean(mfcc_delta2, axis=1)
        mfcc_delta2_std = np.std(mfcc_delta2, axis=1)
        
        # -- 3. Chroma Features --
        chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma_stft, axis=1)
        chroma_std = np.std(chroma_stft, axis=1)
        
        # -- 4. Spectral Centroid --
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spec_centroid_mean = np.mean(spectral_centroid)
        spec_centroid_std = np.std(spectral_centroid)
        
        # -- 5. Spectral Rolloff --
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        spec_rolloff_mean = np.mean(spectral_rolloff)
        spec_rolloff_std = np.std(spectral_rolloff)
        
        # -- 6. Spectral Bandwidth --
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        spec_bandwidth_mean = np.mean(spectral_bandwidth)
        spec_bandwidth_std = np.std(spectral_bandwidth)
        
        # -- 7. Spectral Contrast --
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        spectral_contrast_mean = np.mean(spectral_contrast, axis=1)
        spectral_contrast_std = np.std(spectral_contrast, axis=1)
        
        # -- 8. Zero Crossing Rate --
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        zcr_std = np.std(zcr)
        
        # -- 9. RMS (Root Mean Square Energy) --
        rmse = librosa.feature.rms(y=y)
        rmse_mean = np.mean(rmse)
        rmse_std = np.std(rmse)
        
        # -- 10. Tempo --
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

        # Combine all features into a single feature vector
        features = np.hstack([
            mfccs_mean,                # MFCC mean
            mfccs_std,                 # MFCC std
            mfcc_delta_mean,           # Delta MFCC mean
            mfcc_delta_std,            # Delta MFCC std
            mfcc_delta2_mean,          # Delta-Delta MFCC mean
            mfcc_delta2_std,           # Delta-Delta MFCC std
            chroma_mean,               # Chroma mean
            chroma_std,                # Chroma std
            spec_centroid_mean,
            spec_centroid_std,
            spec_rolloff_mean,
            spec_rolloff_std,
            spec_bandwidth_mean,
            spec_bandwidth_std,
            spectral_contrast_mean,    # shape (7,)
            spectral_contrast_std,     # shape (7,)
            zcr_mean,
            zcr_std,
            rmse_mean,
            rmse_std,
            tempo
        ])
        
        return features
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None
    
def predict_genre(file_path):
    """
    Predicts the genre of an MP3 file using the trained SVM model.
    Returns: Predicted genre label.
    """

    features = extract_features(file_path)

    if features is None:
        return "Error: could not extract features"
    
    # Ensure features are 2D before passing to scaler and model
    features = np.array(features).reshape(1, -1)  # Reshape to (1, features)
    
    # Applying the same normalization during training
    features = scaler.transform(features)

    # Predict genre index and convert to genre name
    genre_index = svm_model.predict(features)[0]
    predicted_genre = label_encoder.inverse_transform([genre_index])[0]

    return predicted_genre