import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
import os
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Custom Dataset
class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.tensor(self.features[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.float32)

# Simple MLP classifier
class TagPredictor(nn.Module):
    def __init__(self, input_dim, num_classes=180):
        super(TagPredictor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# Train function
def train_model(train_loader, model, epochs=20, lr=1e-3):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        running_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}")
    return model

# Inference
def predict(model, test_loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for x_batch, _ in test_loader:
            x_batch = x_batch.to(device)
            outputs = torch.sigmoid(model(x_batch)).cpu().numpy()
            preds.extend(outputs)
    return np.array(preds)

# Main
def run_pipeline(feature_path, label_path, mode="train", model_path="predict/tag_predictor.pt"):
    data = np.load(feature_path)
    ids = list(data.keys())
    features = np.array([data[i] for i in ids])

    with open(label_path) as f:
        label_dict = json.load(f)
    labels = np.array([label_dict[i] for i in ids])

    dataset = FeatureDataset(features, labels)
    loader = DataLoader(dataset, batch_size=32, shuffle=(mode=="train"))

    if mode == "train":
        model = TagPredictor(input_dim=features.shape[1]).to(device)
        model = train_model(loader, model)
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
    else:
        model = TagPredictor(input_dim=features.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        pred_probs = predict(model, loader)
        pred_tags = (pred_probs > 0.5).astype(int)

        # Save predictions
        pred_dict = {ids[i]: pred_tags[i].tolist() for i in range(len(ids))}
        with open("predict/predicted_tags.json", "w") as f:
            json.dump(pred_dict, f, indent=2)
        print("Saved predicted tags to predict/predicted_tags.json")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features/fused_cnn_features.npz")
    parser.add_argument("--labels", default="labels/label_dict.json")
    parser.add_argument("--mode", default="train", choices=["train", "predict"])
    args = parser.parse_args()

    run_pipeline(args.features, args.labels, args.mode)
