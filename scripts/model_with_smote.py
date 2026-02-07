import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import f1_score, recall_score, classification_report, confusion_matrix, accuracy_score, precision_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, to_undirected
import random
from collections import defaultdict
import time
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
from itertools import cycle


# -------------------------
# Focal Loss Implementation
# -------------------------
class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    Args:
        alpha: Weighting factor for rare class (default: 1.0)
        gamma: Focusing parameter (default: 2.0)
        weight: Manual rescaling weight given to each class
        reduction: Specifies the reduction to apply to the output
    """
    def __init__(self, alpha=1.0, gamma=2.0, weight=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        # Compute cross entropy
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        # Compute p_t
        pt = torch.exp(-ce_loss)
        
        # Compute alpha_t (if alpha is a tensor)
        if isinstance(self.alpha, (list, tuple, torch.Tensor)):
            if isinstance(self.alpha, (list, tuple)):
                alpha_t = torch.tensor(self.alpha, device=inputs.device)[targets]
            else:
                alpha_t = self.alpha[targets]
        else:
            alpha_t = self.alpha
        
        # Compute focal loss
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class AdaptiveFocalLoss(nn.Module):
    """
    Adaptive Focal Loss that adjusts alpha weights based on class frequencies.
    """
    def __init__(self, num_classes, gamma=2.0, reduction='mean', adaptive_alpha=True):
        super(AdaptiveFocalLoss, self).__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.reduction = reduction
        self.adaptive_alpha = adaptive_alpha
        self.alpha = None
    
    def update_alpha(self, class_counts):
        """Update alpha weights based on current class distribution."""
        if self.adaptive_alpha:
            # Inverse frequency weighting
            total_samples = class_counts.sum()
            alpha_weights = total_samples / (self.num_classes * class_counts.float())
            # Normalize to prevent extreme values
            self.alpha = alpha_weights / alpha_weights.mean()
        else:
            self.alpha = torch.ones(self.num_classes)
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets].to(inputs.device)
        else:
            alpha_t = 1.0
        
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# -------------------------
# Combined Loss (Focal + Class Balancing)
# -------------------------
class CombinedLoss(nn.Module):
    """
    Combines Focal Loss with class balancing for optimal minority class detection.
    """
    def __init__(self, num_classes, focal_weight=0.7, ce_weight=0.3, gamma=2.0, alpha=None):
        super(CombinedLoss, self).__init__()
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')
        self.focal_weight = focal_weight
        self.ce_weight = ce_weight
    
    def forward(self, inputs, targets):
        focal = self.focal_loss(inputs, targets)
        ce = self.ce_loss(inputs, targets)
        return self.focal_weight * focal + self.ce_weight * ce


# -------------------------
# Optimized GraphSMOTE Implementation
# -------------------------
class GraphSMOTE:
    def __init__(self, k=5, alpha=0.5, beta=0.5, max_samples_per_class=5000):
        """
        Optimized GraphSMOTE for large-scale graph data.
        
        Args:
            k: Number of nearest neighbors to consider
            alpha: Weight for feature interpolation
            beta: Weight for edge generation
            max_samples_per_class: Maximum synthetic samples per class to prevent memory issues
        """
        self.k = k
        self.alpha = alpha
        self.beta = beta
        self.max_samples_per_class = max_samples_per_class
        
    def fit_resample(self, data, target_ratio=1.0, device=None):
        """
        Apply optimized GraphSMOTE to oversample minority classes.
        """
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Running GraphSMOTE on device: {device}")
        
        # Move data to device for faster computation
        x = data.x.to(device)
        y = data.y.to(device)
        train_mask = data.train_mask.to(device)
        
        # Get class distribution from training nodes only
        train_labels = y[train_mask]
        unique_classes, class_counts = torch.unique(train_labels, return_counts=True)
        
        # Find majority class count and calculate targets
        max_count = class_counts.max().item()
        target_counts = {}
        
        for cls, count in zip(unique_classes, class_counts):
            cls_item = cls.item()
            target_count = max(int(max_count * target_ratio), count.item())
            # Cap the number of synthetic samples to prevent memory explosion
            samples_needed = min(target_count - count.item(), self.max_samples_per_class)
            target_counts[cls_item] = max(0, samples_needed)
        
        print(f"Original class distribution: {dict(zip(unique_classes.cpu().tolist(), class_counts.cpu().tolist()))}")
        print(f"Samples to generate per class: {target_counts}")
        
        # Early exit if no samples needed
        total_samples_needed = sum(target_counts.values())
        if total_samples_needed == 0:
            print("No synthetic samples needed.")
            return data
        
        # Pre-compute adjacency information for faster edge generation
        print("Pre-computing adjacency information...")
        adj_dict = self._build_adjacency_dict(data.edge_index, device)
        
        # Generate all synthetic samples efficiently
        print("Generating synthetic samples...")
        synthetic_data = self._generate_synthetic_samples_batch(
            x, y, train_mask, unique_classes, target_counts, adj_dict, device
        )
        
        if synthetic_data is None:
            return data
            
        # Create augmented data
        return self._create_augmented_data_fast(data, synthetic_data, device)
    
    def _build_adjacency_dict(self, edge_index, device):
        """Pre-compute adjacency dictionary for faster edge generation."""
        adj_dict = defaultdict(set)
        edge_index_cpu = edge_index.cpu()
        
        for i in range(edge_index_cpu.size(1)):
            src, dst = edge_index_cpu[0, i].item(), edge_index_cpu[1, i].item()
            adj_dict[src].add(dst)
        
        return adj_dict
    
    def _generate_synthetic_samples_batch(self, x, y, train_mask, unique_classes, 
                                        target_counts, adj_dict, device):
        """Generate all synthetic samples in batches for efficiency."""
        all_synthetic_x = []
        all_synthetic_y = []
        all_synthetic_edges = []
        
        synthetic_node_id = x.size(0)
        
        for cls in unique_classes:
            cls_item = cls.item()
            samples_needed = target_counts.get(cls_item, 0)
            
            if samples_needed == 0:
                continue
                
            print(f"Processing class {cls_item}: generating {samples_needed} samples")
            start_time = time.time()
            
            # Get all nodes of this class from training set
            class_mask = (y == cls) & train_mask
            class_nodes = torch.where(class_mask)[0]
            
            if len(class_nodes) == 0:
                continue
            
            # Convert to CPU for numpy operations if needed
            class_nodes_cpu = class_nodes.cpu()
            class_features = x[class_nodes]  # Keep on device
            
            # Generate samples in batches
            batch_size = min(1000, samples_needed)
            for batch_start in range(0, samples_needed, batch_size):
                batch_end = min(batch_start + batch_size, samples_needed)
                batch_size_actual = batch_end - batch_start
                
                # Sample anchor nodes for this batch
                anchor_indices = torch.randint(0, len(class_nodes), (batch_size_actual,))
                anchor_nodes = class_nodes[anchor_indices]
                
                # Generate synthetic features using vectorized operations
                if len(class_nodes) > 1:
                    # For each anchor, find a random neighbor of the same class
                    neighbor_indices = torch.randint(0, len(class_nodes), (batch_size_actual,))
                    # Ensure neighbor is different from anchor
                    same_mask = neighbor_indices == anchor_indices
                    neighbor_indices[same_mask] = (neighbor_indices[same_mask] + 1) % len(class_nodes)
                    
                    neighbor_nodes = class_nodes[neighbor_indices]
                    
                    # Vectorized interpolation
                    lambda_vals = torch.rand(batch_size_actual, 1, device=device) * self.alpha
                    anchor_features = x[anchor_nodes]
                    neighbor_features = x[neighbor_nodes]
                    
                    synthetic_features = (lambda_vals * anchor_features + 
                                        (1 - lambda_vals) * neighbor_features)
                else:
                    # If only one node in class, just duplicate with noise
                    anchor_features = x[anchor_nodes]
                    noise = torch.randn_like(anchor_features) * 0.01
                    synthetic_features = anchor_features + noise
                
                all_synthetic_x.append(synthetic_features)
                all_synthetic_y.extend([cls_item] * batch_size_actual)
                
                # Generate edges for this batch (simplified for speed)
                batch_edges = self._generate_edges_batch(
                    anchor_nodes.cpu(), synthetic_node_id, batch_size_actual, 
                    adj_dict, class_nodes_cpu
                )
                all_synthetic_edges.extend(batch_edges)
                
                synthetic_node_id += batch_size_actual
            
            print(f"Class {cls_item} completed in {time.time() - start_time:.2f}s")
        
        if not all_synthetic_x:
            return None
            
        # Concatenate all synthetic data
        synthetic_x = torch.cat(all_synthetic_x, dim=0)
        synthetic_y = torch.tensor(all_synthetic_y, dtype=y.dtype, device=device)
        
        return {
            'x': synthetic_x,
            'y': synthetic_y,
            'edges': all_synthetic_edges
        }
    
    def _generate_edges_batch(self, anchor_nodes, start_synthetic_id, batch_size, 
                            adj_dict, class_nodes):
        """Generate edges for a batch of synthetic nodes."""
        edges = []
        
        for i, anchor_idx in enumerate(anchor_nodes.tolist()):
            synthetic_id = start_synthetic_id + i
            
            # Connect to a subset of anchor's neighbors (for speed)
            anchor_neighbors = list(adj_dict.get(anchor_idx, set()))
            if anchor_neighbors:
                # Sample a subset of neighbors
                num_connections = min(3, len(anchor_neighbors))
                selected_neighbors = random.sample(anchor_neighbors, num_connections)
                
                for neighbor in selected_neighbors:
                    if random.random() < self.beta:
                        edges.append([synthetic_id, neighbor])
                        edges.append([neighbor, synthetic_id])
            
            # Connect to 1-2 nodes of the same class
            same_class_candidates = [idx for idx in class_nodes.tolist() if idx != anchor_idx]
            if same_class_candidates:
                num_same_class = min(2, len(same_class_candidates))
                selected = random.sample(same_class_candidates, num_same_class)
                
                for neighbor in selected:
                    if random.random() < self.beta:
                        edges.append([synthetic_id, neighbor])
                        edges.append([neighbor, synthetic_id])
        
        return edges
    
    def _create_augmented_data_fast(self, original_data, synthetic_data, device):
        """Create augmented data efficiently."""
        print("Creating augmented data...")
        
        # Combine features and labels
        new_x = torch.cat([original_data.x, synthetic_data['x'].cpu()], dim=0)
        new_y = torch.cat([original_data.y, synthetic_data['y'].cpu()], dim=0)
        
        # Handle edges
        if synthetic_data['edges']:
            synthetic_edge_tensor = torch.tensor(synthetic_data['edges'], 
                                               dtype=original_data.edge_index.dtype).t()
            new_edge_index = torch.cat([original_data.edge_index, synthetic_edge_tensor], dim=1)
        else:
            new_edge_index = original_data.edge_index
        
        # Create new masks
        original_num_nodes = original_data.x.size(0)
        num_synthetic = synthetic_data['x'].size(0)
        
        new_train_mask = torch.cat([
            original_data.train_mask,
            torch.ones(num_synthetic, dtype=torch.bool)
        ])
        
        new_val_mask = torch.cat([
            original_data.val_mask,
            torch.zeros(num_synthetic, dtype=torch.bool)
        ])
        
        new_test_mask = torch.cat([
            original_data.test_mask,
            torch.zeros(num_synthetic, dtype=torch.bool)
        ])
        
        print(f"Final augmented data: {original_num_nodes} -> {new_x.size(0)} nodes")
        print(f"Final edges: {original_data.edge_index.size(1)} -> {new_edge_index.size(1)}")
        
        return Data(
            x=new_x,
            edge_index=new_edge_index,
            y=new_y,
            train_mask=new_train_mask,
            val_mask=new_val_mask,
            test_mask=new_test_mask
        )


# -------------------------
# Model definition (unchanged)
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
# Enhanced Trainer with Optimized GraphSMOTE
# -------------------------
class GCNTrainerWithSMOTE:
    def __init__(self, data, hidden_dim=64, dropout=0.3, lr=1e-2, weight_decay=5e-4, 
                 patience=15, device=None, use_graphsmote=True, smote_params=None,
                 num_classes=None, inference_only=False, loss_type='cross_entropy',
                 loss_params=None
                ):

        """
        Enhanced GCN Trainer with SMOTE and various loss functions.
        
        Args:
            loss_type: Type of loss function to use. Options:
                - 'cross_entropy': Standard cross-entropy loss with class weights
                - 'focal': Focal loss for hard example mining
                - 'adaptive_focal': Adaptive focal loss with dynamic alpha weights
                - 'combined': Combined focal and cross-entropy loss
            loss_params: Dictionary of parameters for the chosen loss function
        """
        
        self.original_data = data
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_graphsmote = use_graphsmote and not inference_only  # Disable SMOTE for inference-only
        self.inference_only = inference_only
        self.loss_type = loss_type
        self.loss_params = loss_params or {}

        # Handle cases where labels are not available
        if data.y is not None:
            self.num_classes = int(data.y.max().item() + 1)
            has_labels = True
        else:
            if num_classes is None:
                raise ValueError(
                    "num_classes must be specified when data.y is None. "
                    "Either provide labels in data.y or set num_classes explicitly."
                )
            self.num_classes = num_classes
            has_labels = False
            print(f"⚠️  No labels found in data. Using num_classes={num_classes} for inference-only mode.")
        
        # Apply GraphSMOTE if enabled
        if self.use_graphsmote and has_labels:
            default_smote_params = {
                'k': 5, 
                'alpha': 0.5, 
                'beta': 0.3,
                'max_samples_per_class': 10000  # Prevent memory explosion
            }
            smote_params = {**default_smote_params, **(smote_params or {})}
            
            print("Applying optimized GraphSMOTE oversampling...")
            print(f"SMOTE parameters: {smote_params}")
            
            graphsmote = GraphSMOTE(**smote_params)
            self.data = graphsmote.fit_resample(data, target_ratio=0.5, device=self.device)
        else:
            self.data = data
            if not has_labels:
                print("Skipping GraphSMOTE (no labels available)")

        self.num_features = self.data.num_node_features
        # self.num_classes = int(self.data.y.max().item() + 1)

        self.model = GCN(self.num_features, hidden_dim, self.num_classes, dropout).to(self.device)

        # Only initialize optimizer and loss function if we have labels (for training)
        if has_labels and not inference_only:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

            # Initialize loss function based on type
            self.criterion = self._initialize_loss_function(has_labels)
            
        else:
            self.optimizer = None
            self.criterion = None
            if inference_only:
                print("🔮 Inference-only mode: No optimizer or loss function initialized.")

        # training config
        self.config = {
            "input_dim": self.num_features,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "use_graphsmote": use_graphsmote,
            "smote_params": smote_params,
            "num_classes": self.num_classes,
            "inference_only": inference_only,
            "loss_type": loss_type,
            "loss_params": loss_params
        }


    def _initialize_loss_function(self, has_labels):
        """Initialize the appropriate loss function based on loss_type."""
        if not has_labels:
            return None
            
        print(f"Initializing {self.loss_type} loss function...")
        
        if self.loss_type == 'cross_entropy':
            # Calculate class weights from training data (after SMOTE)
            if hasattr(self.data, 'train_mask') and self.data.train_mask is not None:
                y_train = self.data.y[self.data.train_mask].cpu().numpy()
                counts = np.bincount(y_train, minlength=self.num_classes)
                safe_counts = np.where(counts == 0, 1, counts)
                weights = (safe_counts.sum() / safe_counts)
                weights = torch.tensor(weights / weights.mean(), dtype=torch.float, device=self.device)
                return nn.CrossEntropyLoss(weight=weights)
            else:
                return nn.CrossEntropyLoss()
                
        elif self.loss_type == 'focal':
            gamma = self.loss_params.get('gamma', 2.0)
            alpha = self.loss_params.get('alpha', None)
            
            # Auto-compute alpha based on class frequencies if not provided
            if alpha is None and hasattr(self.data, 'train_mask') and self.data.train_mask is not None:
                y_train = self.data.y[self.data.train_mask].cpu().numpy()
                counts = np.bincount(y_train, minlength=self.num_classes)
                safe_counts = np.where(counts == 0, 1, counts)
                # Inverse frequency weighting for focal loss alpha
                alpha_weights = safe_counts.sum() / (self.num_classes * safe_counts)
                alpha = torch.tensor(alpha_weights, dtype=torch.float, device=self.device)
                print(f"Auto-computed alpha weights: {alpha_weights}")
            
            return FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
            
        elif self.loss_type == 'adaptive_focal':
            gamma = self.loss_params.get('gamma', 2.0)
            adaptive_alpha = self.loss_params.get('adaptive_alpha', True)
            
            loss_fn = AdaptiveFocalLoss(
                num_classes=self.num_classes,
                gamma=gamma,
                adaptive_alpha=adaptive_alpha,
                reduction='mean'
            )
            
            # Initialize alpha weights if we have training data
            if hasattr(self.data, 'train_mask') and self.data.train_mask is not None:
                y_train = self.data.y[self.data.train_mask].cpu().numpy()
                counts = np.bincount(y_train, minlength=self.num_classes)
                class_counts = torch.tensor(counts, dtype=torch.float)
                loss_fn.update_alpha(class_counts)
                print(f"Initialized adaptive alpha weights: {loss_fn.alpha}")
            
            return loss_fn
            
        elif self.loss_type == 'combined':
            gamma = self.loss_params.get('gamma', 2.0)
            focal_weight = self.loss_params.get('focal_weight', 0.7)
            ce_weight = self.loss_params.get('ce_weight', 0.3)
            alpha = self.loss_params.get('alpha', None)
            
            # Auto-compute alpha if not provided
            if alpha is None and hasattr(self.data, 'train_mask') and self.data.train_mask is not None:
                y_train = self.data.y[self.data.train_mask].cpu().numpy()
                counts = np.bincount(y_train, minlength=self.num_classes)
                safe_counts = np.where(counts == 0, 1, counts)
                alpha_weights = safe_counts.sum() / (self.num_classes * safe_counts)
                alpha = torch.tensor(alpha_weights, dtype=torch.float, device=self.device)
                print(f"Auto-computed alpha weights for combined loss: {alpha_weights}")
            
            return CombinedLoss(
                num_classes=self.num_classes,
                focal_weight=focal_weight,
                ce_weight=ce_weight,
                gamma=gamma,
                alpha=alpha
            )
            
        else:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}. "
                           f"Supported types: ['cross_entropy', 'focal', 'adaptive_focal', 'combined']")

    
    def train_one_epoch(self):
        if self.inference_only or self.optimizer is None:
            raise RuntimeError("Cannot train in inference-only mode. Initialize with inference_only=False and provide labeled data.")
            
        self.model.train()
        self.optimizer.zero_grad()
        out = self.model(self.data.x.to(self.device), self.data.edge_index.to(self.device))
        loss = self.criterion(out[self.data.train_mask], self.data.y[self.data.train_mask].to(self.device))
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    @torch.no_grad()
    def eval_metrics(self, mask, data=None):
        """Evaluate metrics on specified mask."""
        eval_data = data if data is not None else self.data

        # Check if labels are available
        if eval_data.y is None:
            raise ValueError("Cannot evaluate metrics without ground truth labels (data.y is None)")
            
        self.model.eval()
        out = self.model(eval_data.x.to(self.device), eval_data.edge_index.to(self.device))
        pred = out.argmax(dim=1).cpu().numpy()
        true = eval_data.y.cpu().numpy()
        m = mask.cpu().numpy()

        y_true, y_pred = true[m], pred[m]
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        per_cls_recall = recall_score(y_true, y_pred, average=None, labels=np.arange(self.num_classes), zero_division=0)
        return macro_f1, per_cls_recall, y_true, y_pred

    @torch.no_grad()
    def predict(self, data, mask=None):
        """
        Predict labels for all nodes in the given graph data.
        
        Args:
            data: PyTorch Geometric Data object with graph structure and features
            mask: Optional mask to predict only subset of nodes (if None, predicts all nodes)
            
        Returns:
            predictions: numpy array of predicted class labels
            probabilities: numpy array of class probabilities (softmax outputs)
        """
        self.model.eval()
        
        # Move data to device
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        
        # Forward pass
        logits = self.model(x, edge_index)
        
        # Get probabilities and predictions
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        predictions = logits.argmax(dim=1).cpu().numpy()
        
        # Apply mask if provided
        if mask is not None:
            mask_np = mask.cpu().numpy()
            predictions = predictions[mask_np]
            probabilities = probabilities[mask_np]
        
        return predictions, probabilities

        
    def fit(self, epochs=200):
        if self.inference_only or self.optimizer is None:
            raise RuntimeError("Cannot train in inference-only mode. Initialize with inference_only=False and provide labeled data.")
        
        if self.data.y is None:
            raise RuntimeError("Cannot train without labels. Provide data with labels (data.y) or use inference_only=True.")
        
        best_f1, streak, best_state = -1.0, 0, None

        for epoch in range(1, epochs + 1):
            loss = self.train_one_epoch()

            if epoch % 10 == 0 or epoch == 1:
                # Evaluate on validation set
                if hasattr(self.original_data, 'val_mask') and self.original_data.val_mask is not None:
                    macro_f1, per_cls_recall, _, _ = self.eval_metrics(
                        self.original_data.val_mask, self.original_data
                    )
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
                else:
                    print(f"Epoch {epoch:03d} | loss {loss:.4f} | (no validation set for early stopping)")

        if best_state:
            self.model.load_state_dict(best_state)

    def test(self):
        if self.original_data.y is None:
            raise ValueError("Cannot test without ground truth labels (data.y is None)")
        
        if not hasattr(self.original_data, 'test_mask') or self.original_data.test_mask is None:
            raise ValueError("Cannot test without test mask (data.test_mask is None)")
            
        # Test on original data
        macro_f1, per_cls_recall, y_true, y_pred = self.eval_metrics(
            self.original_data.test_mask, self.original_data
        )
        print("\n=== Final Test Metrics (on original data) ===")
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

        # Update num_classes from loaded metadata if different
        loaded_num_classes = artifact["num_classes"]
        if self.num_classes != loaded_num_classes:
            print(f"⚠️  Updating num_classes from {self.num_classes} to {loaded_num_classes} based on loaded model")
            self.num_classes = loaded_num_classes
        
        # Recreate model with correct architecture
        self.model = GCN(
            input_dim=artifact["config"]["input_dim"],
            hidden_dim=artifact["config"]["hidden_dim"],
            num_classes=artifact["num_classes"],
            dropout=artifact["config"]["dropout"]
        ).to(self.device)

        state_dict = torch.load(os.path.join(artifact_dir, "model.pt"), map_location=self.device)
        self.model.load_state_dict(state_dict)
        print(f"✅ Model loaded from {artifact_dir}")

    
    def model_accuracy(self, data, mask=None, class_names=None, save_dir="results", 
                      file_prefix="model_evaluation", save_plots=True):
        """
        Evaluate model accuracy on given data and save detailed results to files.
        
        Args:
            data: PyTorch Geometric Data object with graph structure, features, and ground truth labels
            mask: Mask specifying which nodes to evaluate (if None, uses all nodes with labels)
            class_names: List of class names for better reporting (if None, uses class indices)
            save_dir: Directory to save results
            file_prefix: Prefix for result files
            save_plots: Whether to save visualization plots
            
        Returns:
            results_dict: Dictionary containing all computed metrics
        """
        # Check if labels are available
        if data.y is None:
            raise ValueError("Cannot evaluate model accuracy without ground truth labels (data.y is None)")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Default mask - use all nodes if not specified
        if mask is None:
            if hasattr(data, 'test_mask') and data.test_mask is not None:
                mask = data.test_mask
            else:
                # Create mask for all nodes that have labels
                mask = torch.ones(data.y.size(0), dtype=torch.bool)
        
        # Get predictions and ground truth
        predictions, probabilities = self.predict(data, mask)
        y_true = data.y[mask].cpu().numpy()
        
        # Set up class names
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(self.num_classes)]
        
        # Calculate comprehensive metrics
        accuracy = accuracy_score(y_true, predictions)
        macro_f1 = f1_score(y_true, predictions, average='macro', zero_division=0)
        micro_f1 = f1_score(y_true, predictions, average='micro', zero_division=0)
        weighted_f1 = f1_score(y_true, predictions, average='weighted', zero_division=0)
        
        macro_precision = precision_score(y_true, predictions, average='macro', zero_division=0)
        micro_precision = precision_score(y_true, predictions, average='micro', zero_division=0)
        weighted_precision = precision_score(y_true, predictions, average='weighted', zero_division=0)
        
        macro_recall = recall_score(y_true, predictions, average='macro', zero_division=0)
        micro_recall = recall_score(y_true, predictions, average='micro', zero_division=0)
        weighted_recall = recall_score(y_true, predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        per_class_f1 = f1_score(y_true, predictions, average=None, labels=np.arange(self.num_classes), zero_division=0)
        per_class_precision = precision_score(y_true, predictions, average=None, labels=np.arange(self.num_classes), zero_division=0)
        per_class_recall = recall_score(y_true, predictions, average=None, labels=np.arange(self.num_classes), zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, predictions, labels=np.arange(self.num_classes))
        
        # Create results dictionary
        results_dict = {
            'timestamp': timestamp,
            'overall_metrics': {
                'accuracy': float(accuracy),
                'macro_f1': float(macro_f1),
                'micro_f1': float(micro_f1),
                'weighted_f1': float(weighted_f1),
                'macro_precision': float(macro_precision),
                'micro_precision': float(micro_precision),
                'weighted_precision': float(weighted_precision),
                'macro_recall': float(macro_recall),
                'micro_recall': float(micro_recall),
                'weighted_recall': float(weighted_recall)
            },
            'per_class_metrics': {
                'class_names': class_names,
                'f1_scores': per_class_f1.tolist(),
                'precision_scores': per_class_precision.tolist(),
                'recall_scores': per_class_recall.tolist()
            },
            'confusion_matrix': cm.tolist(),
            'model_config': self.config,
            'data_info': {
                'total_nodes': int(data.x.size(0)),
                'evaluated_nodes': int(mask.sum().item()),
                'num_features': int(data.x.size(1)),
                'num_classes': int(self.num_classes)
            }
        }
        
        # Save detailed results to JSON
        json_file = os.path.join(save_dir, f"{file_prefix}_detailed_results_{timestamp}.json")
        with open(json_file, 'w') as f:
            json.dump(results_dict, f, indent=4)
        
        # Save classification report to text file
        report_file = os.path.join(save_dir, f"{file_prefix}_classification_report_{timestamp}.txt")
        with open(report_file, 'w') as f:
            f.write(f"Model Evaluation Report - {timestamp}\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Overall Accuracy: {accuracy:.4f}\n")
            f.write(f"Macro F1-Score: {macro_f1:.4f}\n")
            f.write(f"Micro F1-Score: {micro_f1:.4f}\n")
            f.write(f"Weighted F1-Score: {weighted_f1:.4f}\n\n")
            
            f.write("Per-Class Metrics:\n")
            f.write("-" * 30 + "\n")
            for i, class_name in enumerate(class_names):
                f.write(f"{class_name}:\n")
                f.write(f"  Precision: {per_class_precision[i]:.4f}\n")
                f.write(f"  Recall: {per_class_recall[i]:.4f}\n")
                f.write(f"  F1-Score: {per_class_f1[i]:.4f}\n\n")
            
            f.write("\nDetailed Classification Report:\n")
            f.write("-" * 40 + "\n")
            f.write(classification_report(y_true, predictions, target_names=class_names, digits=4))
            
            f.write(f"\n\nConfusion Matrix:\n")
            f.write("-" * 20 + "\n")
            f.write("Rows: True labels, Columns: Predicted labels\n")
            f.write(str(cm))
        
        # Save confusion matrix as CSV
        cm_df = pd.DataFrame(cm, index=[f"True_{name}" for name in class_names], 
                           columns=[f"Pred_{name}" for name in class_names])
        cm_csv_file = os.path.join(save_dir, f"{file_prefix}_confusion_matrix_{timestamp}.csv")
        cm_df.to_csv(cm_csv_file)
        
        # Save per-class metrics as CSV
        metrics_df = pd.DataFrame({
            'Class': class_names,
            'Precision': per_class_precision,
            'Recall': per_class_recall,
            'F1_Score': per_class_f1
        })
        metrics_csv_file = os.path.join(save_dir, f"{file_prefix}_per_class_metrics_{timestamp}.csv")
        metrics_df.to_csv(metrics_csv_file, index=False)
        
        # Create and save plots if requested
        if save_plots:
            try:
                # Confusion matrix heatmap
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=class_names, yticklabels=class_names)
                plt.title(f'Confusion Matrix - {timestamp}')
                plt.xlabel('Predicted Labels')
                plt.ylabel('True Labels')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_confusion_matrix_{timestamp}.png"), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                # Per-class metrics bar plot
                fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
                
                x_pos = np.arange(len(class_names))
                
                ax1.bar(x_pos, per_class_precision, alpha=0.7, color='blue')
                ax1.set_title('Per-Class Precision')
                ax1.set_xticks(x_pos)
                ax1.set_xticklabels(class_names, rotation=45)
                ax1.set_ylabel('Precision')
                
                ax2.bar(x_pos, per_class_recall, alpha=0.7, color='green')
                ax2.set_title('Per-Class Recall')
                ax2.set_xticks(x_pos)
                ax2.set_xticklabels(class_names, rotation=45)
                ax2.set_ylabel('Recall')
                
                ax3.bar(x_pos, per_class_f1, alpha=0.7, color='orange')
                ax3.set_title('Per-Class F1-Score')
                ax3.set_xticks(x_pos)
                ax3.set_xticklabels(class_names, rotation=45)
                ax3.set_ylabel('F1-Score')
                
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_per_class_metrics_{timestamp}.png"), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f"Warning: Could not save plots due to: {e}")
        
        # Print summary to console
        print(f"\n{'='*50}")
        print(f"Model Evaluation Results - {timestamp}")
        print(f"{'='*50}")
        print(f"Overall Accuracy: {accuracy:.4f}")
        print(f"Macro F1-Score: {macro_f1:.4f}")
        print(f"Nodes evaluated: {mask.sum().item()}")
        print(f"Results saved to: {save_dir}")
        print(f"{'='*50}\n")
        
        return results_dict


     # -------------------------
    # Utility Functions for Loss Function Comparison
    # -------------------------
    def compare_loss_functions(data, loss_configs, epochs=150, **trainer_kwargs):
        """
        Compare different loss functions on the same dataset.
        
        Args:
            data: PyTorch Geometric Data object
            loss_configs: List of dictionaries with 'loss_type' and 'loss_params' keys
            epochs: Number of training epochs
            **trainer_kwargs: Additional arguments for GCNTrainerWithSMOTE
            
        Returns:
            results: Dictionary containing results for each loss configuration
        """
        results = {}
        
        for i, config in enumerate(loss_configs):
            loss_type = config['loss_type']
            loss_params = config.get('loss_params', {})
            
            print(f"\n{'='*60}")
            print(f"Training with {loss_type} loss function ({i+1}/{len(loss_configs)})")
            print(f"Loss parameters: {loss_params}")
            print(f"{'='*60}")
            
            # Initialize trainer with current loss configuration
            trainer = GCNTrainerWithSMOTE(
                data=data,
                loss_type=loss_type,
                loss_params=loss_params,
                **trainer_kwargs
            )
            
            # Train the model
            trainer.fit(epochs=epochs)
            
            # Evaluate on test set
            if hasattr(data, 'test_mask') and data.test_mask is not None and data.y is not None:
                macro_f1, per_cls_recall, y_true, y_pred = trainer.eval_metrics(data.test_mask, data)
                
                # Store results
                results[f"{loss_type}_{i}"] = {
                    'loss_type': loss_type,
                    'loss_params': loss_params,
                    'macro_f1': macro_f1,
                    'per_class_recall': per_cls_recall,
                    'predictions': y_pred,
                    'ground_truth': y_true,
                    'trainer': trainer  # Keep reference to trained model
                }
                
                print(f"\n{loss_type} Results:")
                print(f"Macro F1: {macro_f1:.4f}")
                print(f"Per-class Recall: {np.round(per_cls_recall, 3)}")
            
            else:
                print(f"Warning: Cannot evaluate {loss_type} - no test set or labels available")
                results[f"{loss_type}_{i}"] = {
                    'loss_type': loss_type,
                    'loss_params': loss_params,
                    'trainer': trainer
                }
        
        return results
    
    
    def print_loss_comparison_summary(results):
        """Print a summary comparison of different loss functions."""
        print(f"\n{'='*80}")
        print("LOSS FUNCTION COMPARISON SUMMARY")
        print(f"{'='*80}")
        
        # Extract results for comparison
        comparison_data = []
        for key, result in results.items():
            if 'macro_f1' in result:
                comparison_data.append({
                    'Loss Type': result['loss_type'],
                    'Macro F1': result['macro_f1'],
                    'Min Recall': np.min(result['per_class_recall']),
                    'Max Recall': np.max(result['per_class_recall']),
                    'Recall Std': np.std(result['per_class_recall'])
                })
        
        if comparison_data:
            # Sort by macro F1 score
            comparison_data.sort(key=lambda x: x['Macro F1'], reverse=True)
            
            print(f"{'Rank':<4} {'Loss Type':<15} {'Macro F1':<10} {'Min Recall':<12} {'Max Recall':<12} {'Recall Std':<12}")
            print("-" * 80)
            
            for i, data in enumerate(comparison_data, 1):
                print(f"{i:<4} {data['Loss Type']:<15} {data['Macro F1']:<10.4f} "
                      f"{data['Min Recall']:<12.4f} {data['Max Recall']:<12.4f} {data['Recall Std']:<12.4f}")
            
            print(f"\n{'='*80}")
            print(f"🏆 Best performing loss: {comparison_data[0]['Loss Type']} "
                  f"(Macro F1: {comparison_data[0]['Macro F1']:.4f})")
            print(f"{'='*80}\n")
        else:
            print("No evaluation results available for comparison.")
    
    
class EnhancedGCNTrainer(GCNTrainerWithSMOTE):
    """Enhanced GCN Trainer with training curves and comprehensive metrics."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Initialize training history
        self.training_history = {
            'train_loss': [],
            'train_accuracy': [],
            'train_f1': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_f1': [],
            'val_per_class_recall': [],
            'epochs': []
        }
        
        # For ROC curves
        self.roc_data = {}
        
    def train_one_epoch_with_metrics(self, epoch):
        """Enhanced training epoch that tracks comprehensive metrics."""
        if self.inference_only or self.optimizer is None:
            raise RuntimeError("Cannot train in inference-only mode.")
            
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        out = self.model(self.data.x.to(self.device), self.data.edge_index.to(self.device))
        train_out = out[self.data.train_mask]
        train_labels = self.data.y[self.data.train_mask].to(self.device)
        
        # Calculate loss
        loss = self.criterion(train_out, train_labels)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        # Calculate training metrics
        with torch.no_grad():
            train_pred = train_out.argmax(dim=1)
            train_acc = (train_pred == train_labels).float().mean()
            
            # Calculate F1 on training set
            train_pred_np = train_pred.cpu().numpy()
            train_labels_np = train_labels.cpu().numpy()
            train_f1 = f1_score(train_labels_np, train_pred_np, average='macro', zero_division=0)
        
        # Store training metrics
        self.training_history['train_loss'].append(loss.item())
        self.training_history['train_accuracy'].append(train_acc.item())
        self.training_history['train_f1'].append(train_f1)
        self.training_history['epochs'].append(epoch)
        
        return loss.item()
    
    def validate_with_metrics(self, epoch):
        """Validation with comprehensive metric tracking."""
        if not hasattr(self.original_data, 'val_mask') or self.original_data.val_mask is None:
            return None
            
        self.model.eval()
        with torch.no_grad():
            # Forward pass on validation set
            out = self.model(self.original_data.x.to(self.device), 
                           self.original_data.edge_index.to(self.device))
            val_out = out[self.original_data.val_mask]
            val_labels = self.original_data.y[self.original_data.val_mask].to(self.device)
            
            # Calculate validation loss
            val_loss = self.criterion(val_out, val_labels)
            
            # Calculate validation accuracy
            val_pred = val_out.argmax(dim=1)
            val_acc = (val_pred == val_labels).float().mean()
            
            # Calculate validation F1 and per-class recall
            val_pred_np = val_pred.cpu().numpy()
            val_labels_np = val_labels.cpu().numpy()
            val_f1 = f1_score(val_labels_np, val_pred_np, average='macro', zero_division=0)
            val_per_class_recall = recall_score(val_labels_np, val_pred_np, 
                                              average=None, labels=np.arange(self.num_classes), 
                                              zero_division=0)
            
            # Store validation metrics
            self.training_history['val_loss'].append(val_loss.item())
            self.training_history['val_accuracy'].append(val_acc.item())
            self.training_history['val_f1'].append(val_f1)
            self.training_history['val_per_class_recall'].append(val_per_class_recall)
            
            return val_f1, val_per_class_recall
    
    def fit_with_tracking(self, epochs=200, plot_interval=10):
        """Enhanced fit method with metric tracking and optional live plotting."""
        if self.inference_only or self.optimizer is None:
            raise RuntimeError("Cannot train in inference-only mode.")
        
        if self.data.y is None:
            raise RuntimeError("Cannot train without labels.")
        
        best_f1, streak, best_state = -1.0, 0, None
        
        print("Starting training with metric tracking...")
        
        for epoch in range(1, epochs + 1):
            # Train one epoch with metrics
            loss = self.train_one_epoch_with_metrics(epoch)
            
            # Validate with metrics
            val_metrics = self.validate_with_metrics(epoch)
            
            # Print progress
            if epoch % 10 == 0 or epoch == 1:
                if val_metrics is not None:
                    val_f1, per_cls_recall = val_metrics
                    train_f1 = self.training_history['train_f1'][-1]
                    train_acc = self.training_history['train_accuracy'][-1]
                    val_acc = self.training_history['val_accuracy'][-1]
                    
                    print(f"Epoch {epoch:03d} | Train: loss={loss:.4f}, acc={train_acc:.4f}, f1={train_f1:.4f} | "
                          f"Val: acc={val_acc:.4f}, f1={val_f1:.4f}")
                    print(f"  Val per-class recall: {np.round(per_cls_recall, 3)}")
                    
                    # Early stopping logic
                    if val_f1 > best_f1 + 1e-4:
                        best_f1, streak, best_state = val_f1, 0, {
                            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                        }
                    else:
                        streak += 1
                        if streak >= self.config["patience"]:
                            print(f"Early stopping at epoch {epoch}. Best val F1: {best_f1:.4f}")
                            break
                else:
                    train_f1 = self.training_history['train_f1'][-1]
                    train_acc = self.training_history['train_accuracy'][-1]
                    print(f"Epoch {epoch:03d} | Train: loss={loss:.4f}, acc={train_acc:.4f}, f1={train_f1:.4f}")
            
            # Optional: Plot training curves during training
            if plot_interval and epoch % plot_interval == 0 and epoch > 1:
                self.plot_training_curves(save=False, show=False)  # Quick preview
        
        # Load best model if available
        if best_state:
            self.model.load_state_dict(best_state)
            print(f"Loaded best model with validation F1: {best_f1:.4f}")
    
    def plot_training_curves(self, save=True, show=True, save_dir="plots", figsize=(15, 10)):
        """Plot comprehensive training curves."""
        if not self.training_history['epochs']:
            print("No training history available. Run fit_with_tracking() first.")
            return
        
        # Create directory if saving
        if save:
            os.makedirs(save_dir, exist_ok=True)
        
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        epochs = self.training_history['epochs']
        
        # Plot 1: Loss curves
        axes[0, 0].plot(epochs, self.training_history['train_loss'], 
                       label='Training Loss', color='blue', linewidth=2)
        if self.training_history['val_loss']:
            axes[0, 0].plot(epochs, self.training_history['val_loss'], 
                           label='Validation Loss', color='red', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Accuracy curves
        axes[0, 1].plot(epochs, self.training_history['train_accuracy'], 
                       label='Training Accuracy', color='blue', linewidth=2)
        if self.training_history['val_accuracy']:
            axes[0, 1].plot(epochs, self.training_history['val_accuracy'], 
                           label='Validation Accuracy', color='red', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: F1 Score curves
        axes[1, 0].plot(epochs, self.training_history['train_f1'], 
                       label='Training F1', color='blue', linewidth=2)
        if self.training_history['val_f1']:
            axes[1, 0].plot(epochs, self.training_history['val_f1'], 
                           label='Validation F1', color='red', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Training and Validation F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Validation per-class recall evolution (if available)
        if self.training_history['val_per_class_recall']:
            per_class_recalls = np.array(self.training_history['val_per_class_recall'])
            class_names = [f'Class_{i}' for i in range(self.num_classes)]
            
            for i in range(self.num_classes):
                axes[1, 1].plot(epochs, per_class_recalls[:, i], 
                               label=class_names[i], linewidth=2)
            
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].set_title('Per-Class Validation Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # If no validation data, show training loss vs accuracy
            ax_twin = axes[1, 1].twinx()
            line1 = axes[1, 1].plot(epochs, self.training_history['train_loss'], 
                                   'b-', label='Training Loss', linewidth=2)
            line2 = ax_twin.plot(epochs, self.training_history['train_accuracy'], 
                                'r-', label='Training Accuracy', linewidth=2)
            
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss', color='b')
            ax_twin.set_ylabel('Accuracy', color='r')
            axes[1, 1].set_title('Training Loss vs Accuracy')
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            axes[1, 1].legend(lines, labels, loc='center right')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(os.path.join(save_dir, f'training_curves_{timestamp}.png'), 
                       dpi=300, bbox_inches='tight')
            print(f"Training curves saved to {save_dir}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def compute_roc_curves(self, data=None, mask=None, class_names=None):
        """Compute ROC curves for multi-class classification."""
        if data is None:
            data = self.original_data
        
        if data.y is None:
            raise ValueError("Cannot compute ROC curves without ground truth labels")
        
        # Default to test mask if available
        if mask is None:
            if hasattr(data, 'test_mask') and data.test_mask is not None:
                mask = data.test_mask
            else:
                mask = torch.ones(data.y.size(0), dtype=torch.bool)
        
        # Get predictions and probabilities
        predictions, probabilities = self.predict(data, mask)
        y_true = data.y[mask].cpu().numpy()
        
        # Set up class names
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(self.num_classes)]
        
        # Binarize the output for multi-class ROC
        y_true_bin = label_binarize(y_true, classes=np.arange(self.num_classes))
        
        # Handle binary case
        if self.num_classes == 2:
            y_true_bin = y_true_bin.ravel()
        
        # Compute ROC curve and AUC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        if self.num_classes == 2:
            # Binary classification
            fpr[0], tpr[0], _ = roc_curve(y_true_bin, probabilities[:, 1])
            roc_auc[0] = auc(fpr[0], tpr[0])
        else:
            # Multi-class classification
            for i in range(self.num_classes):
                fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], probabilities[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and AUC
        if self.num_classes > 2:
            fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), 
                                                     probabilities.ravel())
            roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Store ROC data
        self.roc_data = {
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc,
            'class_names': class_names,
            'y_true': y_true,
            'probabilities': probabilities
        }
        
        return fpr, tpr, roc_auc
    
    def plot_roc_curves(self, save=True, show=True, save_dir="plots", figsize=(10, 8)):
        """Plot ROC curves for all classes."""
        if not self.roc_data:
            print("No ROC data available. Run compute_roc_curves() first.")
            return
        
        # Create directory if saving
        if save:
            os.makedirs(save_dir, exist_ok=True)
        
        plt.figure(figsize=figsize)
        
        fpr = self.roc_data['fpr']
        tpr = self.roc_data['tpr']
        roc_auc = self.roc_data['roc_auc']
        class_names = self.roc_data['class_names']
        
        # Colors for different classes
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 
                       'purple', 'brown', 'pink', 'gray', 'olive'])
        
        if self.num_classes == 2:
            # Binary classification
            plt.plot(fpr[0], tpr[0], color='darkorange', lw=2,
                    label=f'ROC curve (AUC = {roc_auc[0]:.3f})')
        else:
            # Multi-class classification
            for i, color in zip(range(self.num_classes), colors):
                plt.plot(fpr[i], tpr[i], color=color, lw=2,
                        label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
            
            # Plot micro-average ROC curve
            if "micro" in roc_auc:
                plt.plot(fpr["micro"], tpr["micro"], color='deeppink', linestyle='--', lw=2,
                        label=f'Micro-avg (AUC = {roc_auc["micro"]:.3f})')
        
        # Plot diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.8)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(os.path.join(save_dir, f'roc_curves_{timestamp}.png'), 
                       dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_dir}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_comprehensive_analysis(self, data=None, mask=None, class_names=None, 
                                  save=True, show=True, save_dir="plots"):
        """Generate comprehensive analysis plots including training curves, ROC, and confusion matrix."""
        if save:
            os.makedirs(save_dir, exist_ok=True)
        
        # 1. Plot training curves
        print("Generating training curves...")
        self.plot_training_curves(save=save, show=False, save_dir=save_dir)
        
        # 2. Compute and plot ROC curves
        print("Computing ROC curves...")
        self.compute_roc_curves(data, mask, class_names)
        self.plot_roc_curves(save=save, show=False, save_dir=save_dir)
        
        # 3. Generate model accuracy report (includes confusion matrix)
        print("Generating accuracy analysis...")
        if data is None:
            data = self.original_data
        results = self.model_accuracy(data, mask, class_names, save_dir, save_plots=save)
        
        if show:
            # Show a summary plot combining key metrics
            self.plot_training_summary(save=save, save_dir=save_dir)
        
        print(f"Comprehensive analysis completed. Results saved to {save_dir}")
        return results
    
    def plot_training_summary(self, save=True, save_dir="plots", figsize=(16, 12)):
        """Create a summary plot with all key training metrics."""
        if not self.training_history['epochs'] or not self.roc_data:
            print("Insufficient data for summary plot. Run training and ROC analysis first.")
            return
        
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        epochs = self.training_history['epochs']
        
        # Plot 1: Loss curves (top-left)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(epochs, self.training_history['train_loss'], 'b-', label='Train', linewidth=2)
        if self.training_history['val_loss']:
            ax1.plot(epochs, self.training_history['val_loss'], 'r-', label='Validation', linewidth=2)
        ax1.set_title('Loss Curves')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Accuracy curves (top-middle)
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(epochs, self.training_history['train_accuracy'], 'b-', label='Train', linewidth=2)
        if self.training_history['val_accuracy']:
            ax2.plot(epochs, self.training_history['val_accuracy'], 'r-', label='Validation', linewidth=2)
        ax2.set_title('Accuracy Curves')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: F1 curves (top-right)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(epochs, self.training_history['train_f1'], 'b-', label='Train', linewidth=2)
        if self.training_history['val_f1']:
            ax3.plot(epochs, self.training_history['val_f1'], 'r-', label='Validation', linewidth=2)
        ax3.set_title('F1 Score Curves')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('F1 Score')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: ROC Curves (middle-left, spans 2 columns)
        ax4 = fig.add_subplot(gs[1, :2])
        fpr = self.roc_data['fpr']
        tpr = self.roc_data['tpr']
        roc_auc = self.roc_data['roc_auc']
        class_names = self.roc_data['class_names']
        
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green'])
        
        if self.num_classes == 2:
            ax4.plot(fpr[0], tpr[0], color='darkorange', lw=2,
                    label=f'ROC (AUC = {roc_auc[0]:.3f})')
        else:
            for i, color in zip(range(min(5, self.num_classes)), colors):
                ax4.plot(fpr[i], tpr[i], color=color, lw=2,
                        label=f'{class_names[i][:10]} (AUC = {roc_auc[i]:.3f})')
            
            if "micro" in roc_auc:
                ax4.plot(fpr["micro"], tpr["micro"], color='deeppink', 
                        linestyle='--', lw=2, label=f'Micro-avg (AUC = {roc_auc["micro"]:.3f})')
        
        ax4.plot([0, 1], [0, 1], 'k--', alpha=0.8)
        ax4.set_title('ROC Curves')
        ax4.set_xlabel('False Positive Rate')
        ax4.set_ylabel('True Positive Rate')
        ax4.legend(loc="lower right")
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: AUC Scores Bar Plot (middle-right)
        ax5 = fig.add_subplot(gs[1, 2])
        if self.num_classes <= 10:  # Only show if reasonable number of classes
            auc_scores = [roc_auc[i] for i in range(self.num_classes)]
            class_labels = [name[:8] + '..' if len(name) > 8 else name for name in class_names]
            
            bars = ax5.bar(range(len(auc_scores)), auc_scores, 
                          color=['aqua', 'darkorange', 'cornflowerblue', 'red', 'green'][:len(auc_scores)])
            ax5.set_title('AUC Scores by Class')
            ax5.set_xlabel('Class')
            ax5.set_ylabel('AUC Score')
            ax5.set_xticks(range(len(class_labels)))
            ax5.set_xticklabels(class_labels, rotation=45)
            ax5.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar, score in zip(bars, auc_scores):
                ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Plot 6: Training Progress Summary (bottom, spans all columns)
        ax6 = fig.add_subplot(gs[2, :])
        
        # Create a summary text
        final_train_acc = self.training_history['train_accuracy'][-1]
        final_val_acc = self.training_history['val_accuracy'][-1] if self.training_history['val_accuracy'] else None
        final_train_f1 = self.training_history['train_f1'][-1]
        final_val_f1 = self.training_history['val_f1'][-1] if self.training_history['val_f1'] else None
        mean_auc = np.mean([roc_auc[i] for i in range(self.num_classes)])
        
        summary_text = f"""
            Training Summary:
            • Total Epochs: {len(epochs)}
            • Final Training Accuracy: {final_train_acc:.4f}
            • Final Training F1: {final_train_f1:.4f}"""
                    
        if final_val_acc is not None:
            summary_text += f"""
                • Final Validation Accuracy: {final_val_acc:.4f}
                • Final Validation F1: {final_val_f1:.4f}"""
                
            summary_text += f"""
                • Mean AUC Score: {mean_auc:.4f}
                • Model Configuration: {self.config['loss_type']} loss, {self.config['hidden_dim']} hidden units"""
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        ax6.axis('off')
        
        plt.suptitle('Comprehensive Training Analysis', fontsize=16, fontweight='bold')
        
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(os.path.join(save_dir, f'training_summary_{timestamp}.png'), 
                       dpi=300, bbox_inches='tight')
            print(f"Training summary saved to {save_dir}")
        
        plt.show()
