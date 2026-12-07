"""
Graph Attention Network (GAT) Architecture for Collusion Detection
Implements:
1. Multi-Head Graph Attention Layer with edge feature conditioning
2. Attention weight extraction mechanism for explainability
3. Deep GAT Classifier with skip connections and regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadGATLayer(nn.Module):
    def __init__(self, in_features, out_features, num_heads=4, edge_dim=4, dropout=0.2, alpha=0.2, concat=True):
        super(MultiHeadGATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = nn.Dropout(dropout)
        self.alpha = alpha
        self.edge_dim = edge_dim

        # Linear transformations for node features per head
        self.W = nn.Parameter(torch.empty(size=(num_heads, in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        # Linear transformation for edge features if present
        if edge_dim > 0:
            self.W_e = nn.Parameter(torch.empty(size=(num_heads, edge_dim, out_features)))
            nn.init.xavier_uniform_(self.W_e.data, gain=1.414)
            attn_input_dim = 3 * out_features  # [h_i || h_j || e_ij]
        else:
            self.W_e = None
            attn_input_dim = 2 * out_features  # [h_i || h_j]

        # Attention vector a
        self.a = nn.Parameter(torch.empty(size=(num_heads, attn_input_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, edge_index, edge_attr=None, return_attention=False):
        """
        h: [N, in_features]
        edge_index: [2, E]
        edge_attr: [E, edge_dim]
        """
        N = h.size(0)
        E = edge_index.size(1)
        src, dst = edge_index[0], edge_index[1]

        # Transform node features: [heads, N, out_features]
        h_trans = torch.matmul(h.unsqueeze(0), self.W)  # [H, N, out_features]

        # Extract source and target node representations for each edge
        h_src = h_trans[:, src, :]  # [H, E, out_features]
        h_dst = h_trans[:, dst, :]  # [H, E, out_features]

        if self.W_e is not None and edge_attr is not None:
            e_trans = torch.matmul(edge_attr.unsqueeze(0), self.W_e)  # [H, E, out_features]
            edge_cat = torch.cat([h_src, h_dst, e_trans], dim=-1)     # [H, E, 3*out_features]
        else:
            edge_cat = torch.cat([h_src, h_dst], dim=-1)             # [H, E, 2*out_features]

        # Compute unnormalized attention scores
        # edge_cat: [H, E, D], a: [H, D, 1] -> e: [H, E]
        e = self.leakyrelu(torch.matmul(edge_cat, self.a).squeeze(-1))

        # Softmax over incoming neighbors for each target node
        # Using numerically stable scatter softmax
        alpha = torch.zeros_like(e)
        for h_idx in range(self.num_heads):
            # Compute exp(e - max_e) per target node
            e_head = e[h_idx]
            max_val = torch.zeros(N, device=h.device).fill_(-1e9)
            max_val.scatter_reduce_(0, dst, e_head, reduce="amax", include_self=False)
            exp_e = torch.exp(e_head - max_val[dst])
            
            denom = torch.zeros(N, device=h.device).fill_(1e-12)
            denom.scatter_add_(0, dst, exp_e)
            alpha[h_idx] = exp_e / denom[dst]

        alpha_drop = self.dropout(alpha)  # [H, E]

        # Message passing & aggregation
        # Weighted neighbor node representations
        out_heads = []
        for h_idx in range(self.num_heads):
            # messages: [E, out_features]
            msg = h_src[h_idx] * alpha_drop[h_idx].unsqueeze(-1)
            out = torch.zeros(N, self.out_features, device=h.device)
            out.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.out_features), msg)
            out_heads.append(out)

        if self.concat:
            # Concatenate heads along feature dimension
            h_prime = torch.cat(out_heads, dim=-1)  # [N, num_heads * out_features]
        else:
            # Average heads
            h_prime = torch.mean(torch.stack(out_heads, dim=0), dim=0)  # [N, out_features]

        if return_attention:
            # Return mean attention weights across heads
            mean_alpha = torch.mean(alpha, dim=0)
            return h_prime, mean_alpha

        return h_prime

class ProcurementGAT(nn.Module):
    """
    End-to-End Graph Attention Network for Bidder Collusion Screening
    2 GAT Layers + Multi-Head Attention + Residual / Dense Classifier
    """
    def __init__(self, in_features, hidden_dim=32, num_heads=4, edge_dim=4, dropout=0.25):
        super(ProcurementGAT, self).__init__()
        
        # Layer 1: Multi-head attention (outputs concatenated hidden representations)
        self.gat1 = MultiHeadGATLayer(
            in_features=in_features,
            out_features=hidden_dim,
            num_heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=True
        )
        
        # Layer 2: Multi-head attention (outputs averaged hidden representations)
        self.gat2 = MultiHeadGATLayer(
            in_features=hidden_dim * num_heads,
            out_features=hidden_dim,
            num_heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=False
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Dense classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.BatchNorm1d(16),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1)  # Binary logit output
        )

    def forward(self, x, edge_index, edge_attr=None, return_attention=False):
        # First GAT Layer
        if return_attention:
            h1, alpha1 = self.gat1(x, edge_index, edge_attr, return_attention=True)
            h1 = F.elu(h1)
            h1 = self.dropout(h1)
            
            # Second GAT Layer
            h2, alpha2 = self.gat2(h1, edge_index, edge_attr, return_attention=True)
            h2 = F.elu(h2)
            
            logits = self.classifier(h2).squeeze(-1)
            probs = torch.sigmoid(logits)
            return probs, logits, (alpha1, alpha2)
        else:
            h1 = self.gat1(x, edge_index, edge_attr, return_attention=False)
            h1 = F.elu(h1)
            h1 = self.dropout(h1)
            
            h2 = self.gat2(h1, edge_index, edge_attr, return_attention=False)
            h2 = F.elu(h2)
            
            logits = self.classifier(h2).squeeze(-1)
            probs = torch.sigmoid(logits)
            return probs, logits

if __name__ == "__main__":
    # Smoke test model
    N = 260
    in_feats = 9
    E = 1200
    x = torch.randn(N, in_feats)
    edge_index = torch.randint(0, N, (2, E))
    edge_attr = torch.randn(E, 4)
    
    model = ProcurementGAT(in_features=in_feats, hidden_dim=16, num_heads=4, edge_dim=4)
    probs, logits, (a1, a2) = model(x, edge_index, edge_attr, return_attention=True)
    print("GAT Model initialized and tested successfully!")
    print(f"Output probs shape: {probs.shape}, Attention 1 shape: {a1.shape}, Attention 2 shape: {a2.shape}")
