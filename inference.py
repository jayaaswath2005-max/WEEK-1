import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from train import EfficientNetRegressor, feature_cols, MODEL_PATH, DEVICE

def predict_price(csv_path):
    df = pd.read_csv(csv_path)

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    df = df.fillna(0)
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    model = EfficientNetRegressor(input_dim=len(feature_cols))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    X = torch.tensor(df[feature_cols].values.astype(np.float32)).to(DEVICE)
    with torch.no_grad():
        preds = model(X).cpu().numpy().flatten()

    df["PredictedPriceEuro"] = preds
    df.to_csv("predicted_prices.csv", index=False)
    print("✅ Predictions saved to predicted_prices.csv")

if __name__ == "__main__":
    predict_price("ElectricCarData_Clean.csv")
