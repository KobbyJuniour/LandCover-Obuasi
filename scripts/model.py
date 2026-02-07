import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, recall_score, classification_report, confusion_matrix
import numpy as np
from torch_geometric.nn import GCNConv


# -------------------------
# Model definition
# -------------------------
class GCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.2):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


# -------------------------
# Trainer / Manager
# -------------------------
class GCNTrainer:
    def __init__(self, data, hidden_dim=64, dropout=0.3, lr=1e-2, weight_decay=5e-4, patience=15, device=None):
        self.data = data
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.num_features = data.num_node_features
        self.num_classes = int(data.y.max().item() + 1)

        self.model = GCN(self.num_features, hidden_dim, self.num_classes, dropout).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        # class weights from train
        y_train = data.y[data.train_mask].cpu().numpy()
        counts = np.bincount(y_train, minlength=self.num_classes)
        safe_counts = np.where(counts == 0, 1, counts)
        weights = (safe_counts.sum() / safe_counts)
        weights = torch.tensor(weights / weights.mean(), dtype=torch.float, device=self.device)
        self.criterion = nn.CrossEntropyLoss(weight=weights)

        # training config
        self.config = {
            "input_dim": self.num_features,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
        }

    def train_one_epoch(self):
        self.model.train()
        self.optimizer.zero_grad()
        out = self.model(self.data.x.to(self.device), self.data.edge_index.to(self.device))
        loss = self.criterion(out[self.data.train_mask], self.data.y[self.data.train_mask].to(self.device))
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    @torch.no_grad()
    def eval_metrics(self, mask):
        self.model.eval()
        out = self.model(self.data.x.to(self.device), self.data.edge_index.to(self.device))
        pred = out.argmax(dim=1).cpu().numpy()
        true = self.data.y.cpu().numpy()
        m = mask.cpu().numpy()

        y_true, y_pred = true[m], pred[m]
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        per_cls_recall = recall_score(y_true, y_pred, average=None, labels=np.arange(self.num_classes), zero_division=0)
        return macro_f1, per_cls_recall, y_true, y_pred

    def fit(self, epochs=200):
        best_f1, streak, best_state = -1.0, 0, None

        for epoch in range(1, epochs + 1):
            loss = self.train_one_epoch()

            if epoch % 10 == 0 or epoch == 1:
                macro_f1, per_cls_recall, _, _ = self.eval_metrics(self.data.val_mask)
                print(f"Epoch {epoch:03d} | loss {loss:.4f} | macro-F1 {macro_f1:.4f}")
                print("  per-class recall:", np.round(per_cls_recall, 3))

                if macro_f1 > best_f1 + 1e-4:
                    best_f1, streak, best_state = macro_f1, 0, {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
                else:
                    streak += 1
                    if streak >= self.config["patience"]:
                        print(f"Early stopping at epoch {epoch}. Best macro-F1: {best_f1:.4f}")
                        break

        if best_state:
            self.model.load_state_dict(best_state)

    def test(self):
        macro_f1, per_cls_recall, y_true, y_pred = self.eval_metrics(self.data.test_mask)
        print("\n=== Final Test Metrics ===")
        print("Macro-F1:", round(macro_f1, 4))
        print("Per-class recall:", np.round(per_cls_recall, 3))
        print("\nClassification report:")
        print(classification_report(y_true, y_pred, digits=3, zero_division=0))

        cm = confusion_matrix(y_true, y_pred, labels=np.arange(self.num_classes))
        print("\nConfusion matrix (rows=true, cols=pred):\n", cm)

    def save(self, class_names, save_dir="artifacts"):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(save_dir, "model.pt"))

        artifact = {
            "num_classes": self.num_classes,
            "class_names": class_names,
            "config": self.config,
        }
        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(artifact, f, indent=4)

        print(f"✅ Model + metadata saved to {save_dir}")

    def load(self, artifact_dir):
        with open(os.path.join(artifact_dir, "metadata.json"), "r") as f:
            artifact = json.load(f)

        self.model = GCN(
            input_dim=artifact["config"]["input_dim"],
            hidden_dim=artifact["config"]["hidden_dim"],
            num_classes=artifact["num_classes"],
            dropout=artifact["config"]["dropout"]
        ).to(self.device)

        state_dict = torch.load(os.path.join(artifact_dir, "model.pt"), map_location=self.device)
        self.model.load_state_dict(state_dict)
        print(f"✅ Model loaded from {artifact_dir}")
