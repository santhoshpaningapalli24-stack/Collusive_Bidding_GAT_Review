"""
Data Loader & Preprocessor for Karnataka e-Procurement Dataset
Handles data schema validation, missing values, date parsing, and summary statistics.
"""

import os
import pandas as pd
import numpy as np

class ProcurementDataLoader:
    def __init__(self, data_dir=None):
        if data_dir is None:
            # Default to local karnataka_procurement_dataset dir
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate = os.path.join(base_dir, "karnataka_procurement_dataset")
            if os.path.exists(candidate):
                self.data_dir = candidate
            else:
                self.data_dir = base_dir
        else:
            self.data_dir = data_dir

        self.bidders_df = None
        self.tenders_df = None
        self.bids_df = None
        self.ground_truth_df = None

    def load_data(self):
        """Load and clean all four procurement datasets."""
        bidders_path = os.path.join(self.data_dir, "bidders.csv")
        tenders_path = os.path.join(self.data_dir, "tenders.csv")
        bids_path = os.path.join(self.data_dir, "bids.csv")
        gt_path = os.path.join(self.data_dir, "ground_truth_collusion_rings.csv")

        # Load bidders
        self.bidders_df = pd.read_csv(bidders_path)
        self.bidders_df["years_active"] = pd.to_numeric(self.bidders_df["years_active"], errors="coerce").fillna(1)
        self.bidders_df["registered_district"] = self.bidders_df["registered_district"].fillna("Unknown")

        # Load tenders
        self.tenders_df = pd.read_csv(tenders_path)
        self.tenders_df["e_published_date"] = pd.to_datetime(self.tenders_df["e_published_date"], errors="coerce")
        self.tenders_df["bid_submission_closing_date"] = pd.to_datetime(self.tenders_df["bid_submission_closing_date"], errors="coerce")
        self.tenders_df["tender_value_inr_lakh"] = pd.to_numeric(self.tenders_df["tender_value_inr_lakh"], errors="coerce").fillna(0)
        self.tenders_df["emd_inr"] = pd.to_numeric(self.tenders_df["emd_inr"], errors="coerce").fillna(0)
        self.tenders_df["is_seeded_collusive"] = self.tenders_df["is_seeded_collusive"].astype(bool)

        # Load bids
        self.bids_df = pd.read_csv(bids_path)
        self.bids_df["bid_amount_inr_lakh"] = pd.to_numeric(self.bids_df["bid_amount_inr_lakh"], errors="coerce").fillna(0)
        self.bids_df["is_winner"] = self.bids_df["is_winner"].astype(bool)

        # Load ground truth rings (for evaluation only)
        if os.path.exists(gt_path):
            self.ground_truth_df = pd.read_csv(gt_path)
        else:
            self.ground_truth_df = pd.DataFrame(columns=["bidder_id", "ring_id", "ring_size"])

        # Create bidder collusion label map
        collusive_bidders = set(self.ground_truth_df["bidder_id"].unique())
        self.bidders_df["is_collusive"] = self.bidders_df["bidder_id"].isin(collusive_bidders)

        return self.bidders_df, self.tenders_df, self.bids_df, self.ground_truth_df

    def get_summary_stats(self):
        """Compute basic summary statistics."""
        if self.bidders_df is None:
            self.load_data()
        
        return {
            "total_bidders": len(self.bidders_df),
            "collusive_bidders": int(self.bidders_df["is_collusive"].sum()),
            "total_tenders": len(self.tenders_df),
            "collusive_tenders": int(self.tenders_df["is_seeded_collusive"].sum()),
            "total_bids": len(self.bids_df),
            "avg_bids_per_tender": float(len(self.bids_df) / max(1, len(self.tenders_df))),
            "num_collusion_rings": int(self.ground_truth_df["ring_id"].nunique()) if len(self.ground_truth_df) > 0 else 0,
        }

if __name__ == "__main__":
    loader = ProcurementDataLoader()
    bidders, tenders, bids, gt = loader.load_data()
    print("DataLoader successfully loaded data!")
    print(loader.get_summary_stats())
