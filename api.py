from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import os

app = Flask(__name__)
CORS(app)

class MLP_VBG(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1   = nn.Linear(input_dim, 128)
        self.bn1   = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.3)
        self.fc2   = nn.Linear(128, 64)
        self.bn2   = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(0.3)
        self.fc3   = nn.Linear(64, 32)
        self.bn3   = nn.BatchNorm1d(32)
        self.drop3 = nn.Dropout(0.2)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.drop3(F.relu(self.bn3(self.fc3(x))))
        return torch.sigmoid(self.output(x))

model = MLP_VBG(14)
model.load_state_dict(torch.load("mlp_vbg_best.pt", weights_only=True))
model.eval()

scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        features = np.array([[
            data["v106"],
            data["v701"],
            data["v218"],
            data["v714"],
            data["v191"],
            data["v136"],
            data["JUSTIFY"],
            data["DIFF_AGE"],
            data["v025_2"],
            data["v501_1"],
            data["v501_2"],
            data["v501_3"],
            data["v501_4"],
            data["v501_5"],
        ]], dtype=np.float32)
        features_scaled = scaler.transform(features)
        X_tensor = torch.tensor(features_scaled, dtype=torch.float32)
        with torch.no_grad():
            proba = model(X_tensor).item()
        return jsonify({
            "probabilite_vbg"     : round(proba * 100, 1),
            "probabilite_securite": round((1 - proba) * 100, 1),
            "risque"              : bool(proba >= 0.50)
        })
    except Exception as e:
        return jsonify({"erreur": str(e)}), 400

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "API en ligne"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

