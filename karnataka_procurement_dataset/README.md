# Karnataka e-Procurement Dataset (Synthetic, v1)

**This is a synthetic dataset**, generated to mirror the structure and fields of
real Karnataka KPPP / CPPP tender-award records. It exists so you can build,
test, and demo your full pipeline (graph construction → GAT → SHAP → dashboard)
*before or alongside* collecting real scraped/official records. Say so plainly
in your report and review presentation — do not present this as real government
data.

Regenerate anytime with `generate_karnataka_procurement_data.py` (seeded, so
results are reproducible: `SEED = 42`).

## Files

| File | Rows | Description |
|---|---|---|
| `bidders.csv` | 260 | One row per bidding firm: name, registered district, GST state code, years active |
| `tenders.csv` | 1,400 | One row per tender: organisation, district, category, value, dates, winner, bid count |
| `bids.csv` | 7,334 | One row per (tender, bidder) bid — **these are your graph edges** |
| `ground_truth_collusion_rings.csv` | 41 | Which bidders were seeded into a collusive ring, and which ring — **evaluation only, never feed this into the model as a feature** |

## What's realistic vs. simulated

- Department names, districts, work categories, GST state code (29 = Karnataka) are real.
- Bid amounts, dates, firm names, and win outcomes are simulated.
- **9 collusive rings** (3–6 firms each, 41 firms total) are seeded across **252 of 1,400 tenders (18%)**.
  Within a ring: members co-bid repeatedly, take turns winning (bid rotation), and
  losing bids cluster just above the winning bid (cover bidding) — the two classic
  signatures the literature (Imhof et al., Huber & Imhof) uses to detect real cartels.
- Validated signal strength: ring-member pairs co-bid together **~20x more often**
  than non-ring pairs (19.8 vs 1.25 average shared tenders) — a real GAT should be
  able to learn this.

## Quick start: build the bidder-tender graph

```python
import pandas as pd
import networkx as nx

bidders = pd.read_csv("bidders.csv")
tenders = pd.read_csv("tenders.csv")
bids = pd.read_csv("bids.csv")

G = nx.Graph()
G.add_nodes_from(bidders.bidder_id, node_type="bidder")
G.add_nodes_from(tenders.tender_id, node_type="tender")

for _, row in bids.iterrows():
    G.add_edge(row.tender_id, row.bidder_id,
               bid_amount=row.bid_amount_inr_lakh,
               is_winner=row.is_winner)

print(G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")
```

## Suggested engineered features (per your abstract)

- **Bidding frequency**: `bids.groupby("bidder_id").size()`
- **Win frequency**: `bids[bids.is_winner].groupby("bidder_id").size()`
- **Repeated co-participation**: count shared tenders per bidder pair (see validation
  snippet logic — pairwise co-occurrence across `bids.groupby("tender_id")`)
- **Bid tightness**: std. dev. of losing bids relative to the winning bid within a
  tender — tight clustering above the winner is a cover-bidding signal
- **District/category concentration**: does a bidder only ever win in one district
  or category (possible market allocation)?

## Evaluating your GAT

Use `ground_truth_collusion_rings.csv` only to compute precision/recall/AUC after
training — treat detecting these 41 seeded firms (and not the other ~219) as your
target, the way the papers in your literature survey validate against known cartels.

## Moving to real data

When you have scraped/official KPPP or CPPP records, keep the same column names
(`tender_id`, `bidder_id`, `bid_amount_...`, `is_winner`, etc.) and your
graph-construction and GAT code will work unchanged — swap the CSVs, not the
pipeline.
