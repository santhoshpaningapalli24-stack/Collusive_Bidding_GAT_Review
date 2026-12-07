"""
Training & Evaluation Pipeline for Procurement GAT
Features:
- Stratified Train/Val/Test Split
- Weighted BCE loss for class imbalance
- Comprehensive metrics: Precision, Recall, F1, ROC-AUC, PR-AUC
- Model checkpointing and result export
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

from data_loader import ProcurementDataLoader
from graph_builder import ProcurementGraphBuilder
from gat_model import ProcurementGAT

def train_gat_model(
    epochs=150,
    lr=0.005,
    hidden_dim=32,
    num_heads=4,
    weight_decay=1e-4,
    random_state=42,
    save_dir=None
):
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    if save_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        save_dir = os.path.join(base_dir, "models")
    os.makedirs(save_dir, exist_ok=True)

    # 1. Load data
    loader = ProcurementDataLoader()
    bidders, tenders, bids, gt = loader.load_data()

    # 2. Build graph & extract tensors
    builder = ProcurementGraphBuilder(bidders, tenders, bids, gt)
    builder.build_bipartite_graph()
    builder.build_cobidding_graph(min_shared_tenders=1)
    data = builder.get_pyg_data_tensors()

    X = data["x"]
    Y = data["y"]
    edge_index = data["edge_index"]
    edge_attr = data["edge_attr"]
    df = data["df"]
    feature_names = data["feature_names"]

    N = X.shape[0]
    indices = np.arange(N)
    labels = Y.numpy()

    # Stratified split: 70% train, 15% val, 15% test
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, random_state=random_state, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=random_state, stratify=labels[temp_idx]
    )

    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    # 3. Model setup
    pos_count = Y[train_mask].sum().item()
    neg_count = train_mask.sum().item() - pos_count
    pos_weight = torch.tensor([neg_count / max(1.0, pos_count)], dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = ProcurementGAT(
        in_features=X.shape[1],
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        edge_dim=edge_attr.shape[1],
        dropout=0.25
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=15)

    best_val_f1 = 0.0
    best_weights = None

    print(f"Starting GAT Training for {epochs} epochs...")
    print(f"Nodes: {N} (Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)})")
    print(f"Edges: {edge_index.shape[1]}, Features: {X.shape[1]}")

    history = {"train_loss": [], "val_f1": [], "val_auc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        probs, logits = model(X, edge_index, edge_attr)
        loss = criterion(logits[train_mask], Y[train_mask])
        
        loss.backward()
        optimizer.step()

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            v_probs, v_logits = model(X, edge_index, edge_attr)
            v_preds = (v_probs[val_mask] >= 0.5).cpu().numpy().astype(int)
            v_targets = Y[val_mask].cpu().numpy().astype(int)
            
            val_f1 = f1_score(v_targets, v_preds, zero_division=0)
            try:
                val_auc = roc_auc_score(v_targets, v_probs[val_mask].cpu().numpy())
            except ValueError:
                val_auc = 0.5
            
            scheduler.step(val_f1)

            history["train_loss"].append(float(loss.item()))
            history["val_f1"].append(float(val_f1))
            history["val_auc"].append(float(val_auc))

            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 25 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")

    # Load best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)

    # 4. Final Test Set Evaluation
    model.eval()
    with torch.no_grad():
        all_probs, all_logits, (alpha1, alpha2) = model(X, edge_index, edge_attr, return_attention=True)
        
        t_probs = all_probs[test_mask].cpu().numpy()
        t_preds = (t_probs >= 0.5).astype(int)
        t_targets = Y[test_mask].cpu().numpy().astype(int)

        accuracy = float(accuracy_score(t_targets, t_preds))
        precision = float(precision_score(t_targets, t_preds, zero_division=0))
        recall = float(recall_score(t_targets, t_preds, zero_division=0))
        f1 = float(f1_score(t_targets, t_preds, zero_division=0))
        roc_auc = float(roc_auc_score(t_targets, t_probs))
        pr_auc = float(average_precision_score(t_targets, t_probs))
        cm = confusion_matrix(t_targets, t_preds).tolist()

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "test_samples": len(test_idx),
        "test_positives": int(t_targets.sum())
    }

    print("\n--- FINAL TEST EVALUATION METRICS ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # 5. Export Model & Predictions
    model_path = os.path.join(save_dir, "gat_collusion_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_features": X.shape[1],
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "edge_dim": edge_attr.shape[1],
        "feature_names": feature_names,
        "metrics": metrics
    }, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save metrics JSON
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Save bidder predictions dataframe
    pred_df = df.copy()
    pred_df["collusion_probability"] = all_probs.cpu().numpy()
    pred_df["predicted_collusive"] = (pred_df["collusion_probability"] >= 0.5).astype(int)
    pred_df["split"] = "train"
    pred_df.loc[val_idx, "split"] = "val"
    pred_df.loc[test_idx, "split"] = "test"
    
    pred_path = os.path.join(save_dir, "bidder_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Predictions saved to: {pred_path}")

    # Return everything for downstream modules
    return {
        "model": model,
        "metrics": metrics,
        "pred_df": pred_df,
        "tensors": data,
        "attention": (alpha1.cpu().numpy(), alpha2.cpu().numpy())
    }

if __name__ == "__main__":
    train_gat_model()
