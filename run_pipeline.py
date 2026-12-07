"""
Master Pipeline Runner for Karnataka Collusive Bidding Detection
Executes the full 7-stage workflow from the Research Paper:
1. Data Preprocessing
2. Graph Construction & Feature Engineering
3. GAT Model Training & Optimization
4. Evaluation & Metrics Calculation
5. GAT Attention Weight Extraction
6. SHAP Feature Attribution
7. Figure & Report Generation
"""

import os
import sys
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from sklearn.metrics import roc_curve, precision_recall_curve

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data_loader import ProcurementDataLoader
from graph_builder import ProcurementGraphBuilder
from gat_model import ProcurementGAT
from train import train_gat_model
from explainability import ProcurementExplainer

def run_entire_project(epochs=120, lr=0.005, hidden_dim=32, num_heads=4):
    print("=" * 70)
    print(">> KARNATAKA PUBLIC E-PROCUREMENT COLLUSION SCREENING PIPELINE")
    print("   Graph Visual Analytics & Attention Networks (GATs) with SHAP")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # Stage 1: Load Data
    print("\n[Stage 1/7] Loading and Preprocessing Procurement Data...")
    loader = ProcurementDataLoader()
    bidders, tenders, bids, gt = loader.load_data()
    summary = loader.get_summary_stats()
    print(f"  * Total Tenders: {summary['total_tenders']:,} (Collusive: {summary['collusive_tenders']})")
    print(f"  * Total Bidders: {summary['total_bidders']} (Collusive: {summary['collusive_bidders']})")
    print(f"  * Total Bids: {summary['total_bids']:,} (Avg Bids/Tender: {summary['avg_bids_per_tender']:.2f})")
    print(f"  * Seeded Collusive Rings: {summary['num_collusion_rings']}")

    # Stage 2: Graph Construction & Feature Engineering
    print("\n[Stage 2/7] Constructing Bipartite & Co-Bidding Graphs...")
    builder = ProcurementGraphBuilder(bidders, tenders, bids, gt)
    G_bip = builder.build_bipartite_graph()
    G_cobid = builder.build_cobidding_graph(min_shared_tenders=1)
    data = builder.get_pyg_data_tensors()
    print(f"  * Bipartite Graph: {G_bip.number_of_nodes()} nodes, {G_bip.number_of_edges()} edges")
    print(f"  * Co-Bidding Graph: {G_cobid.number_of_nodes()} bidder nodes, {G_cobid.number_of_edges()} edges")
    print(f"  * Engineered Node Features: {len(data['feature_names'])} features")

    # Stage 3 & 4: Train GAT Model and Evaluate
    print("\n[Stage 3/7 & 4/7] Training Graph Attention Network (GAT)...")
    results = train_gat_model(
        epochs=epochs,
        lr=lr,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        save_dir=models_dir
    )
    metrics = results["metrics"]
    pred_df = results["pred_df"]
    model = results["model"]

    # Stage 5: GAT Attention Analysis
    print("\n[Stage 5/7] Extracting Learned GAT Attention Weights...")
    explainer = ProcurementExplainer(model, data, pred_df, save_dir=models_dir)
    df_attn = explainer.extract_top_attention_edges(top_k=100)
    
    # Calculate cartel attention concentration
    intra_cartel_attn = df_attn[df_attn["is_intra_cartel"]]["gat_attention_weight"].mean()
    inter_cartel_attn = df_attn[~df_attn["is_intra_cartel"]]["gat_attention_weight"].mean()
    print(f"  * Average Intra-Cartel Attention: {intra_cartel_attn:.4f}")
    print(f"  * Average Non-Cartel Attention:   {inter_cartel_attn:.4f}")
    if inter_cartel_attn > 0:
        print(f"  * Attention Focus Factor: {intra_cartel_attn / inter_cartel_attn:.2f}x higher on cartel partners!")

    # Stage 6: SHAP Feature Attributions
    print("\n[Stage 6/7] Computing SHAP Explainability Values...")
    global_df, shap_df = explainer.compute_shap_explanations(n_samples=50)

    # Stage 7: Generate Publication Figures
    print("\n[Stage 7/7] Generating Evaluation & Explainability Visualizations...")
    
    # Figure 1: Confusion Matrix & Metrics Summary
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cm = np.array(metrics["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Legitimate", "Collusive"],
                yticklabels=["Legitimate", "Collusive"])
    axes[0].set_title(f"Test Confusion Matrix\nAccuracy: {metrics['accuracy']:.1%} | F1: {metrics['f1_score']:.3f}", fontsize=12)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Global SHAP Barplot
    sns.barplot(data=global_df, x="mean_abs_shap", y="feature", hue="feature", palette="viridis", legend=False, ax=axes[1])
    axes[1].set_title("Global Feature Importance (mean |SHAP value|)", fontsize=12)
    axes[1].set_xlabel("Mean |SHAP Value|")
    plt.tight_layout()
    fig_path = os.path.join(models_dir, "evaluation_summary.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"  * Evaluation plot saved to: {fig_path}")

    print("\n" + "=" * 70)
    print("[SUCCESS] PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"  * Test Accuracy:  {metrics['accuracy']:.2%}")
    print(f"  * Test Precision: {metrics['precision']:.2%}")
    print(f"  * Test Recall:    {metrics['recall']:.2%}")
    print(f"  * Test F1-Score:  {metrics['f1_score']:.3f}")
    print(f"  * Test ROC-AUC:   {metrics['roc_auc']:.3f}")
    print("=" * 70)

if __name__ == "__main__":
    run_entire_project()
