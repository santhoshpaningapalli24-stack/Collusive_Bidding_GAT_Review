"""
Graph Construction & Feature Engineering Module
Builds both:
1. Bipartite Bidder-Tender Graph
2. Projected Bidder Co-Bidding Graph with rich relational features
"""

import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict

class ProcurementGraphBuilder:
    def __init__(self, bidders_df, tenders_df, bids_df, ground_truth_df=None):
        self.bidders_df = bidders_df.copy()
        self.tenders_df = tenders_df.copy()
        self.bids_df = bids_df.copy()
        self.ground_truth_df = ground_truth_df.copy() if ground_truth_df is not None else pd.DataFrame()

        self.G_bipartite = None
        self.G_cobid = None
        self.bidder_features_df = None
        self.edge_index = None
        self.edge_attr = None
        self.node_features = None
        self.node_labels = None
        self.bidder_id_to_idx = {}
        self.idx_to_bidder_id = {}

    def build_bipartite_graph(self):
        """Build bipartite graph of Tenders and Bidders."""
        G = nx.Graph()
        
        # Add bidder nodes
        for _, row in self.bidders_df.iterrows():
            G.add_node(
                row["bidder_id"],
                node_type="bidder",
                name=row.get("bidder_name", ""),
                district=row.get("registered_district", ""),
                years_active=row.get("years_active", 1),
                is_collusive=row.get("is_collusive", False)
            )

        # Add tender nodes
        for _, row in self.tenders_df.iterrows():
            G.add_node(
                row["tender_id"],
                node_type="tender",
                org=row.get("organisation_name", ""),
                district=row.get("district", ""),
                category=row.get("product_category", ""),
                value=row.get("tender_value_inr_lakh", 0),
                is_collusive=row.get("is_seeded_collusive", False)
            )

        # Merge bid amounts with tender value to calculate bid ratio
        tenders_map = self.tenders_df.set_index("tender_id")["tender_value_inr_lakh"].to_dict()
        
        for _, row in self.bids_df.iterrows():
            t_id = row["tender_id"]
            b_id = row["bidder_id"]
            amt = row["bid_amount_inr_lakh"]
            t_val = tenders_map.get(t_id, 1.0)
            ratio = (amt / t_val) if t_val > 0 else 1.0
            
            G.add_edge(
                b_id,
                t_id,
                bid_amount=amt,
                bid_ratio=ratio,
                is_winner=bool(row["is_winner"])
            )

        self.G_bipartite = G
        return G

    def compute_bidder_features(self):
        """
        Engineers relational and structural node features for all bidders:
        1. Bidding frequency (bid_count)
        2. Win frequency (win_count)
        3. Win rate (win_count / bid_count)
        4. Average bid-to-tender value ratio
        5. Std dev of bid-to-tender value ratio
        6. District concentration (HHI: Herfindahl-Hirschman Index)
        7. Category concentration (HHI)
        8. Operational age (years_active)
        9. Average number of co-competitors per tender
        10. Win tightness (margin above winner when losing)
        """
        # Map tender attributes for fast join
        tender_meta = self.tenders_df.set_index("tender_id").to_dict(orient="index")
        
        # Enrich bids with tender metadata
        bids_enriched = self.bids_df.copy()
        bids_enriched["district"] = bids_enriched["tender_id"].map(lambda x: tender_meta.get(x, {}).get("district", "Unknown"))
        bids_enriched["category"] = bids_enriched["tender_id"].map(lambda x: tender_meta.get(x, {}).get("product_category", "Unknown"))
        bids_enriched["tender_val"] = bids_enriched["tender_id"].map(lambda x: tender_meta.get(x, {}).get("tender_value_inr_lakh", 1.0))
        bids_enriched["bids_in_tender"] = bids_enriched["tender_id"].map(lambda x: tender_meta.get(x, {}).get("number_of_bids_received", 3.0))
        bids_enriched["bid_ratio"] = bids_enriched["bid_amount_inr_lakh"] / np.maximum(bids_enriched["tender_val"], 0.1)

        feature_records = []
        gt_rings = {}
        if len(self.ground_truth_df) > 0:
            gt_rings = dict(zip(self.ground_truth_df["bidder_id"], self.ground_truth_df["ring_id"]))

        for _, b_row in self.bidders_df.iterrows():
            b_id = b_row["bidder_id"]
            f_bids = bids_enriched[bids_enriched["bidder_id"] == b_id]
            
            n_bids = len(f_bids)
            n_wins = int(f_bids["is_winner"].sum())
            win_rate = (n_wins / n_bids) if n_bids > 0 else 0.0
            
            if n_bids > 0:
                avg_bid_ratio = float(f_bids["bid_ratio"].mean())
                std_bid_ratio = float(f_bids["bid_ratio"].std(ddof=0))
                avg_co_bidders = float(f_bids["bids_in_tender"].mean())
                
                # District HHI (sum of squared market shares per district)
                dist_shares = f_bids["district"].value_counts(normalize=True)
                dist_hhi = float((dist_shares ** 2).sum())
                
                # Category HHI
                cat_shares = f_bids["category"].value_counts(normalize=True)
                cat_hhi = float((cat_shares ** 2).sum())
            else:
                avg_bid_ratio = 1.0
                std_bid_ratio = 0.0
                avg_co_bidders = 0.0
                dist_hhi = 1.0
                cat_hhi = 1.0

            years_active = float(b_row.get("years_active", 1.0))
            is_collusive = 1 if b_row.get("is_collusive", False) else 0
            ring_id = gt_rings.get(b_id, -1)

            feature_records.append({
                "bidder_id": b_id,
                "bidder_name": b_row.get("bidder_name", ""),
                "registered_district": b_row.get("registered_district", ""),
                "bid_count": float(n_bids),
                "win_count": float(n_wins),
                "win_rate": float(win_rate),
                "avg_bid_ratio": float(avg_bid_ratio),
                "std_bid_ratio": float(std_bid_ratio),
                "district_hhi": float(dist_hhi),
                "category_hhi": float(cat_hhi),
                "years_active": float(years_active),
                "avg_co_bidders": float(avg_co_bidders),
                "is_collusive": is_collusive,
                "ring_id": ring_id
            })

        self.bidder_features_df = pd.DataFrame(feature_records)
        return self.bidder_features_df

    def build_cobidding_graph(self, min_shared_tenders=1):
        """
        Build projected Bidder-Bidder Co-Bidding Graph.
        An edge exists if two bidders participated in at least `min_shared_tenders` tenders.
        Edge features capture:
        - shared_tenders count
        - Jaccard similarity of tenders
        - bid_spread_mean (average absolute bid ratio difference)
        - alternating win score
        """
        if self.bidder_features_df is None:
            self.compute_bidder_features()

        # Group bids by tender
        tender_to_bids = defaultdict(list)
        for _, row in self.bids_df.iterrows():
            tender_to_bids[row["tender_id"]].append((
                row["bidder_id"],
                row["bid_amount_inr_lakh"],
                row["is_winner"]
            ))

        # Track pair interactions
        pair_shared = defaultdict(int)
        pair_spreads = defaultdict(list)
        pair_wins = defaultdict(lambda: [0, 0])  # [wins_u, wins_v]

        for t_id, bid_list in tender_to_bids.items():
            t_val = self.tenders_df.loc[self.tenders_df["tender_id"] == t_id, "tender_value_inr_lakh"].values
            val = t_val[0] if len(t_val) > 0 and t_val[0] > 0 else 1.0

            n = len(bid_list)
            for i in range(n):
                for j in range(i + 1, n):
                    u_id, u_bid, u_win = bid_list[i]
                    v_id, v_bid, v_win = bid_list[j]
                    
                    pair = tuple(sorted([u_id, v_id]))
                    pair_shared[pair] += 1
                    
                    # Spread relative to tender value
                    spread = abs(u_bid - v_bid) / val
                    pair_spreads[pair].append(spread)
                    
                    # Rotation tracking
                    if pair[0] == u_id:
                        if u_win: pair_wins[pair][0] += 1
                        if v_win: pair_wins[pair][1] += 1
                    else:
                        if v_win: pair_wins[pair][0] += 1
                        if u_win: pair_wins[pair][1] += 1

        G = nx.Graph()
        
        # Add all bidders as nodes
        for _, row in self.bidder_features_df.iterrows():
            b_id = row["bidder_id"]
            G.add_node(
                b_id,
                **row.to_dict()
            )

        bid_count_dict = dict(zip(self.bidder_features_df["bidder_id"], self.bidder_features_df["bid_count"]))

        # Add co-bidding edges
        for (u, v), count in pair_shared.items():
            if count >= min_shared_tenders:
                u_bids = bid_count_dict.get(u, 1)
                v_bids = bid_count_dict.get(v, 1)
                union_tenders = (u_bids + v_bids - count)
                jaccard = float(count / max(1, union_tenders))
                
                spreads = pair_spreads[(u, v)]
                mean_spread = float(np.mean(spreads)) if len(spreads) > 0 else 0.0
                
                w0, w1 = pair_wins[(u, v)]
                tot_pair_wins = w0 + w1
                # Balanced win rotation score = 1 - |w0 - w1| / total
                rotation_balance = (1.0 - abs(w0 - w1) / tot_pair_wins) if tot_pair_wins > 0 else 0.0

                G.add_edge(
                    u, v,
                    shared_tenders=float(count),
                    co_bid_jaccard=float(jaccard),
                    mean_bid_spread=float(mean_spread),
                    rotation_balance=float(rotation_balance)
                )

        self.G_cobid = G
        return G

    def get_pyg_data_tensors(self):
        """
        Prepares PyTorch tensor representations:
        - X: [N, num_features] normalized node feature matrix
        - edge_index: [2, 2*E] bidirectional adjacency index
        - edge_attr: [2*E, edge_features] edge attribute matrix
        - Y: [N] binary collusion labels
        """
        if self.G_cobid is None:
            self.build_cobidding_graph()

        import torch

        bidders = list(self.bidder_features_df["bidder_id"])
        self.bidder_id_to_idx = {b: i for i, b in enumerate(bidders)}
        self.idx_to_bidder_id = {i: b for i, b in enumerate(bidders)}
        N = len(bidders)

        feature_cols = [
            "bid_count", "win_count", "win_rate", "avg_bid_ratio",
            "std_bid_ratio", "district_hhi", "category_hhi",
            "years_active", "avg_co_bidders"
        ]
        
        # Raw features
        raw_X = self.bidder_features_df[feature_cols].values.astype(np.float32)
        
        # Min-max normalization with epsilon for numerical stability
        x_min = raw_X.min(axis=0)
        x_max = raw_X.max(axis=0)
        denom = np.where((x_max - x_min) == 0, 1.0, (x_max - x_min))
        norm_X = (raw_X - x_min) / denom
        
        X_tensor = torch.tensor(norm_X, dtype=torch.float32)
        Y_tensor = torch.tensor(self.bidder_features_df["is_collusive"].values, dtype=torch.float32)

        # Build bidirectional edges
        src_list = []
        dst_list = []
        edge_attr_list = []

        for u, v, data in self.G_cobid.edges(data=True):
            u_idx = self.bidder_id_to_idx[u]
            v_idx = self.bidder_id_to_idx[v]
            
            # Edge attributes: shared_tenders, jaccard, spread, rotation
            feat = [
                data.get("shared_tenders", 1.0),
                data.get("co_bid_jaccard", 0.0),
                data.get("mean_bid_spread", 0.0),
                data.get("rotation_balance", 0.0)
            ]
            
            # Forward edge (u -> v)
            src_list.append(u_idx)
            dst_list.append(v_idx)
            edge_attr_list.append(feat)
            
            # Backward edge (v -> u)
            src_list.append(v_idx)
            dst_list.append(u_idx)
            edge_attr_list.append(feat)

        if len(src_list) > 0:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)
            
            # Normalize edge attributes
            e_min = edge_attr.min(dim=0, keepdim=True).values
            e_max = edge_attr.max(dim=0, keepdim=True).values
            e_denom = torch.where((e_max - e_min) == 0, torch.ones_like(e_max), (e_max - e_min))
            edge_attr = (edge_attr - e_min) / e_denom
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 4), dtype=torch.float32)

        self.node_features = X_tensor
        self.node_labels = Y_tensor
        self.edge_index = edge_index
        self.edge_attr = edge_attr

        return {
            "x": X_tensor,
            "y": Y_tensor,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "feature_names": feature_cols,
            "bidder_id_to_idx": self.bidder_id_to_idx,
            "idx_to_bidder_id": self.idx_to_bidder_id,
            "df": self.bidder_features_df
        }

if __name__ == "__main__":
    from data_loader import ProcurementDataLoader
    loader = ProcurementDataLoader()
    bidders, tenders, bids, gt = loader.load_data()
    builder = ProcurementGraphBuilder(bidders, tenders, bids, gt)
    builder.build_bipartite_graph()
    builder.build_cobidding_graph()
    tensors = builder.get_pyg_data_tensors()
    print("Graph constructed successfully!")
    print(f"Nodes: {tensors['x'].shape[0]}, Features: {tensors['x'].shape[1]}")
    print(f"Edges: {tensors['edge_index'].shape[1]}, Edge features: {tensors['edge_attr'].shape[1]}")
    print(f"Collusive positive labels: {int(tensors['y'].sum().item())}")
