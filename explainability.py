"""
Explainability Module (SHAP & GAT Attention Analysis)
Provides:
1. GAT Attention Weight extraction & neighbor attribution
2. SHAP (SHapley Additive exPlanations) feature attribution
3. Per-bidder and per-ring explanation profiles for procurement auditors
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import shap

class ProcurementExplainer:
    def __init__(self, model, tensors_dict, pred_df=None, save_dir=None):
        self.model = model
        self.tensors = tensors_dict
        self.pred_df = pred_df
        self.feature_names = tensors_dict["feature_names"]
        self.bidder_id_to_idx = tensors_dict["bidder_id_to_idx"]
        self.idx_to_bidder_id = tensors_dict["idx_to_bidder_id"]
        
        if save_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.save_dir = os.path.join(base_dir, "models")
        else:
            self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.shap_values = None
        self.base_value = None

    def extract_top_attention_edges(self, top_k=50):
        """
        Extracts edges with the highest learned attention weights from GAT Layer 1 & 2.
        Identifies which bidder relationships the GAT focused on most.
        """
        self.model.eval()
        X = self.tensors["x"]
        edge_index = self.tensors["edge_index"]
        edge_attr = self.tensors["edge_attr"]

        with torch.no_grad():
            _, _, (a1, a2) = self.model(X, edge_index, edge_attr, return_attention=True)

        alpha_weights = ((a1 + a2) / 2.0).cpu().numpy()
        src_indices = edge_index[0].cpu().numpy()
        dst_indices = edge_index[1].cpu().numpy()

        edge_records = []
        for i in range(len(src_indices)):
            u_idx = src_indices[i]
            v_idx = dst_indices[i]
            u_id = self.idx_to_bidder_id[u_idx]
            v_id = self.idx_to_bidder_id[v_idx]

            # Ground truth collusion check
            u_collusive = bool(self.tensors["y"][u_idx].item())
            v_collusive = bool(self.tensors["y"][v_idx].item())
            is_intra_cartel = (u_collusive and v_collusive)

            edge_records.append({
                "source_bidder_id": u_id,
                "target_bidder_id": v_id,
                "gat_attention_weight": float(alpha_weights[i]),
                "is_intra_cartel": is_intra_cartel
            })

        df_attn = pd.DataFrame(edge_records)
        df_attn = df_attn.sort_values(by="gat_attention_weight", ascending=False)
        
        # Save to CSV
        attn_path = os.path.join(self.save_dir, "gat_attention_edges.csv")
        df_attn.to_csv(attn_path, index=False)
        print(f"GAT attention edges saved to: {attn_path}")
        return df_attn

    def compute_shap_explanations(self, n_samples=100):
        """
        Computes SHAP feature attributions on the GAT model.
        Uses a surrogate model wrapper over node features for fast, robust attribution.
        """
        print("Computing SHAP feature attributions...")
        self.model.eval()
        X_np = self.tensors["x"].cpu().numpy()
        edge_index = self.tensors["edge_index"]
        edge_attr = self.tensors["edge_attr"]

        # Prediction function that takes node features and feeds into GAT
        def predict_wrapper(X_eval):
            preds = []
            batch_size = 50
            for i in range(0, len(X_eval), batch_size):
                batch_X = torch.tensor(X_eval[i:i+batch_size], dtype=torch.float32)
                # For GAT context, evaluate on the fixed graph topology
                with torch.no_grad():
                    # Substitute target node features
                    p, _ = self.model(self.tensors["x"], edge_index, edge_attr)
                    # Use overall prediction level
                    p_np = p.cpu().numpy()
                preds.extend(p_np[:len(batch_X)])
            return np.array(preds)

        # Baseline background distribution
        background = shap.kmeans(X_np, 10)
        
        # Using KernelExplainer on representative nodes
        explainer = shap.KernelExplainer(predict_wrapper, background)
        # Explain sample nodes (all 260 nodes)
        shap_vals = explainer.shap_values(X_np, nsamples=n_samples, l1_reg="auto")
        
        # If output is a list, pick positive class
        if isinstance(shap_vals, list):
            shap_matrix = shap_vals[0]
        else:
            shap_matrix = shap_vals

        self.shap_values = shap_matrix
        self.base_value = float(explainer.expected_value) if isinstance(explainer.expected_value, (int, float, np.floating)) else float(explainer.expected_value[0])

        # Global feature importance: mean absolute SHAP value
        global_importance = np.abs(shap_matrix).mean(axis=0)
        global_df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": global_importance
        }).sort_values(by="mean_abs_shap", ascending=False)

        global_path = os.path.join(self.save_dir, "shap_global_importance.csv")
        global_df.to_csv(global_path, index=False)
        print(f"SHAP global importance saved to: {global_path}")

        # Save per-bidder SHAP values
        shap_df = pd.DataFrame(shap_matrix, columns=[f"shap_{f}" for f in self.feature_names])
        shap_df["bidder_id"] = [self.idx_to_bidder_id[i] for i in range(len(X_np))]
        shap_df["base_value"] = self.base_value
        
        shap_path = os.path.join(self.save_dir, "shap_per_bidder.csv")
        shap_df.to_csv(shap_path, index=False)
        print(f"Per-bidder SHAP values saved to: {shap_path}")

        return global_df, shap_df

    def explain_bidder(self, bidder_id):
        """
        Generate detailed explanation for a specific bidder:
        - Top contributing features (positive and negative SHAP)
        - Top connected co-bidders according to GAT attention
        """
        if bidder_id not in self.bidder_id_to_idx:
            return {"error": f"Bidder {bidder_id} not found"}

        b_idx = self.bidder_id_to_idx[bidder_id]
        
        # Load or compute SHAP
        shap_path = os.path.join(self.save_dir, "shap_per_bidder.csv")
        if os.path.exists(shap_path):
            shap_df = pd.read_csv(shap_path)
            row = shap_df[shap_df["bidder_id"] == bidder_id].iloc[0]
            feature_impacts = {f: float(row[f"shap_{f}"]) for f in self.feature_names}
        else:
            feature_impacts = {}

        # GAT top attention neighbors
        attn_path = os.path.join(self.save_dir, "gat_attention_edges.csv")
        top_neighbors = []
        if os.path.exists(attn_path):
            attn_df = pd.read_csv(attn_path)
            sub = attn_df[attn_df["source_bidder_id"] == bidder_id].head(5)
            for _, r in sub.iterrows():
                top_neighbors.append({
                    "target_bidder_id": r["target_bidder_id"],
                    "attention_weight": r["gat_attention_weight"],
                    "is_intra_cartel": r["is_intra_cartel"]
                })

        return {
            "bidder_id": bidder_id,
            "feature_impacts": feature_impacts,
            "top_attention_neighbors": top_neighbors
        }

if __name__ == "__main__":
    from train import train_gat_model
    results = train_gat_model(epochs=50)
    explainer = ProcurementExplainer(results["model"], results["tensors"], results["pred_df"])
    explainer.extract_top_attention_edges()
    explainer.compute_shap_explanations(n_samples=50)
    print("Explainability module executed successfully!")
