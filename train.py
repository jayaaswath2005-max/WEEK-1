import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tqdm import tqdm
import os

# =========================
# CONFIG
# =========================
CSV_PATH = "ElectricCarData_Clean.csv"
MODEL_PATH = "efficientnet_price_model.pth"
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# DATASET CLASS
# =========================
class CarDataset(Dataset):
    def __init__(self, df, num_features, target):
        self.X = df[num_features].values.astype(np.float32)
        self.y = df[target].values.astype(np.float32)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["PriceEuro"])  # Drop rows without target

# Encode categorical features
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# Split features and target
target_col = "PriceEuro"
feature_cols = [c for c in df.columns if c != target_col]

# Normalize numeric features
scaler = StandardScaler()
df[feature_cols] = scaler.fit_transform(df[feature_cols])

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

train_data = CarDataset(train_df, feature_cols, target_col)
val_data = CarDataset(val_df, feature_cols, target_col)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

# =========================
# MODEL SETUP
# =========================
class EfficientNetRegressor(nn.Module):
    def __init__(self, input_dim):
        super(EfficientNetRegressor, self).__init__()
        # Using EfficientNet backbone for feature extraction
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()  # Remove final layer
        self.fc = nn.Sequential(
            nn.Linear(in_features + input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        # EfficientNet expects image-like input, but we’re using it as a feature processor
        # So just use dummy tensor through avgpool to keep structure
        bsz = x.shape[0]
        dummy = torch.zeros((bsz, 3, 224, 224), device=x.device)
        features = self.backbone(dummy).view(bsz, -1)
        combined = torch.cat([features, x], dim=1)
        return self.fc(combined)

model = EfficientNetRegressor(input_dim=len(feature_cols)).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =========================
# TRAIN LOOP
# =========================
best_val_loss = np.inf

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE).unsqueeze(1)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)

    train_loss /= len(train_loader.dataset)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE).unsqueeze(1)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            val_loss += loss.item() * X_batch.size(0)
    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_PATH)

print("✅ Training complete. Best model saved to", MODEL_PATH)
