from flask import Flask, request, jsonify, send_from_directory, render_template
import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model (optional — if you want to use CNN predictions)
MODEL_PATH = "trained_model.h5"
model = load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

# Ensure folders exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Extract audio features (for text output)
def extract_audio_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=None)
        duration = librosa.get_duration(y=audio, sr=sr)
        rms = np.mean(librosa.feature.rms(y=audio))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
        centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
        bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr))
        
        features = {
            "Sampling Rate": sr,
            "Duration (s)": duration,
            "RMS Energy": rms,
            "Zero Crossing Rate": zcr,
            "Spectral Centroid": centroid,
            "Spectral Bandwidth": bandwidth,
            "Spectral Rolloff": rolloff
        }
        return features
    except Exception as e:
        return {"error": str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"})
    
    file_path = os.path.join("uploads", file.filename)
    file.save(file_path)

    # Extract features and create text output
    features = extract_audio_features(file_path)

    # Write output to text file
    result_filename = os.path.splitext(file.filename)[0] + "_analysis.txt"
    result_path = os.path.join("results", result_filename)
    with open(result_path, "w") as f:
        for key, value in features.items():
            f.write(f"{key}: {value}\n")

    # Return the text file as downloadable output
    return send_from_directory(directory="results", path=result_filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)



