"""
Synthetic Karnataka Public e-Procurement Dataset Generator
------------------------------------------------------------
Generates a realistic bidder-tender dataset mirroring the schema of
Karnataka's KPPP / CPPP tender & Award-of-Contract records, with
deliberately injected collusive bidding rings (cover bidding + bid
rotation) so a GAT-based detector has genuine structure to learn from.

THIS IS SYNTHETIC DATA — built for developing and testing your graph
construction + GAT pipeline before (or alongside) collecting real
scraped/official records. Clearly label it as synthetic in your report.

Output (./output/):
  tenders.csv   - one row per tender
  bidders.csv   - one row per bidder (firm)
  bids.csv      - one row per (tender, bidder) bid — the graph edges
  ground_truth_collusion_rings.csv - which bidders were seeded as colluding (for evaluation only)
"""

import numpy as np
import pandas as pd
import random
import os
import datetime

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Reference vocab: real Karnataka departments, districts, work categories
# ---------------------------------------------------------------------------
DEPARTMENTS = [
    "Public Works Department (PWD)",
    "Rural Development & Panchayat Raj (RDPR)",
    "Bengaluru Water Supply & Sewerage Board (BWSSB)",
    "Bangalore Electricity Supply Company (BESCOM)",
    "Karnataka Urban Infrastructure Development & Finance Corporation (KUIDFC)",
    "Health & Family Welfare Department",
    "Karnataka Power Transmission Corporation Ltd (KPTCL)",
    "Municipal Administration Department",
    "Department of Public Instruction",
    "Karnataka State Road Transport Corporation (KSRTC)",
    "Minor Irrigation Department",
    "Forest, Ecology & Environment Department",
]

DISTRICTS = [
    "Bengaluru Urban", "Mysuru", "Belagavi", "Kalaburagi", "Dakshina Kannada",
    "Dharwad", "Ballari", "Tumakuru", "Shivamogga", "Vijayapura",
    "Hassan", "Udupi", "Raichur", "Chikkamagaluru", "Kolar",
]

CATEGORIES = [
    "Civil Works - Road Construction", "Civil Works - Building Construction",
    "Water Supply & Sanitation", "Electrical Works", "Supply of Medical Equipment",
    "Supply of Furniture", "IT Hardware & Software Supply", "Consultancy Services",
    "Drilling & Borewell Works", "Solar Energy Installation",
]

FIRM_PREFIXES = [
    "Sri", "Shree", "New", "Modern", "United", "National", "Karnataka", "South India",
    "Deccan", "Bengaluru", "Sapthagiri", "Vishwa", "Ananya", "Nandi", "Cauvery",
    "Malnad", "Suvarna", "Vijaya", "Chamundi", "Bhagya",
]
FIRM_CORES = [
    "Constructions", "Infra Projects", "Builders", "Engineers", "Enterprises",
    "Contractors", "Infratech", "Associates", "Industries", "Ventures",
    "Electricals", "Traders", "Suppliers", "Works", "Corporation",
]
FIRM_SUFFIXES = ["Pvt Ltd", "Pvt. Ltd.", "& Co", "LLP", ""]

def make_firm_name(rng):
    return f"{rng.choice(FIRM_PREFIXES)} {rng.choice(FIRM_CORES)} {rng.choice(FIRM_SUFFIXES)}".strip()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_BIDDERS = 260
N_TENDERS = 1400
N_COLLUSIVE_RINGS = 9
RING_SIZE_RANGE = (3, 6)
START_DATE = datetime.date(2023, 4, 1)
END_DATE = datetime.date(2025, 3, 31)

rng = np.random.default_rng(SEED)
pyrng = random.Random(SEED)

# ---------------------------------------------------------------------------
# 1. Generate bidders
# ---------------------------------------------------------------------------
bidder_rows = []
seen_names = set()
for i in range(1, N_BIDDERS + 1):
    while True:
        name = make_firm_name(pyrng)
        if name not in seen_names:
            seen_names.add(name)
            break
    district = pyrng.choice(DISTRICTS)
    bidder_rows.append({
        "bidder_id": f"BDR{i:04d}",
        "bidder_name": name,
        "registered_district": district,
        "pan_prefix": f"{pyrng.choice('ABCFGHLJPT')}{''.join(pyrng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=4))}",  # partial/fake, format-only
        "gstin_state_code": "29",  # Karnataka GST state code
        "years_active": int(rng.integers(1, 22)),
    })
bidders_df = pd.DataFrame(bidder_rows)

# ---------------------------------------------------------------------------
# 2. Seed collusive rings (subset of bidders who will co-bid & rotate wins)
# ---------------------------------------------------------------------------
all_ids = bidders_df["bidder_id"].tolist()
pyrng.shuffle(all_ids)
rings = []
idx = 0
for r in range(N_COLLUSIVE_RINGS):
    size = pyrng.randint(*RING_SIZE_RANGE)
    ring_members = all_ids[idx: idx + size]
    idx += size
    if len(ring_members) >= 3:
        rings.append(ring_members)

ring_lookup = {}  # bidder_id -> ring index
for r_idx, members in enumerate(rings):
    for m in members:
        ring_lookup[m] = r_idx

non_ring_bidders = [b for b in all_ids if b not in ring_lookup]

# ---------------------------------------------------------------------------
# 3. Generate tenders
# ---------------------------------------------------------------------------
def random_date(start, end):
    delta = (end - start).days
    return start + datetime.timedelta(days=int(rng.integers(0, delta)))

tender_rows = []
for i in range(1, N_TENDERS + 1):
    dept = pyrng.choice(DEPARTMENTS)
    district = pyrng.choice(DISTRICTS)
    category = pyrng.choice(CATEGORIES)
    published = random_date(START_DATE, END_DATE)
    closing = published + datetime.timedelta(days=int(rng.integers(14, 45)))
    value_lakh = round(float(rng.lognormal(mean=3.2, sigma=1.0)), 2)  # skewed, in INR lakh
    tender_rows.append({
        "tender_id": f"KA-TND-{i:05d}",
        "organisation_name": dept,
        "district": district,
        "product_category": category,
        "tender_value_inr_lakh": value_lakh,
        "emd_inr": round(value_lakh * 100000 * 0.02, 2),  # ~2% EMD
        "e_published_date": published.isoformat(),
        "bid_submission_closing_date": closing.isoformat(),
    })
tenders_df = pd.DataFrame(tender_rows)

# ---------------------------------------------------------------------------
# 4. Generate bids (the bidder<->tender edges)
#    - Competitive tenders: 3-8 independent bidders, lowest bid wins
#    - Collusive tenders: a ring bids together; a designated "turn" member
#      submits an artificially low bid and wins; others submit cover bids
#      (slightly higher, spaced out) — classic bid-rotation signature
# ---------------------------------------------------------------------------
bid_rows = []
ring_turn_counter = {r: 0 for r in range(len(rings))}

# decide which tenders are collusive: rings collectively touch ~18% of tenders
collusive_tender_flags = np.zeros(len(tenders_df), dtype=bool)
n_collusive_tenders = int(0.18 * len(tenders_df))
collusive_tender_idx = pyrng.sample(range(len(tenders_df)), n_collusive_tenders)
for i in collusive_tender_idx:
    collusive_tender_flags[i] = True

for row_i, trow in tenders_df.iterrows():
    tender_id = trow["tender_id"]
    base_value = trow["tender_value_inr_lakh"]

    if collusive_tender_flags[row_i] and rings:
        ring_idx = pyrng.randrange(len(rings))
        members = rings[ring_idx]
        n_bidders_here = pyrng.randint(3, len(members)) if len(members) >= 3 else len(members)
        participants = pyrng.sample(members, n_bidders_here)

        # rotate the winner among ring members using a running counter
        turn = ring_turn_counter[ring_idx] % len(members)
        ring_turn_counter[ring_idx] += 1
        winner = members[turn] if members[turn] in participants else participants[0]

        # occasionally add 1 genuine outside bidder to look less suspicious
        if pyrng.random() < 0.35 and non_ring_bidders:
            participants.append(pyrng.choice(non_ring_bidders))

        base_bid = base_value * (0.94 + rng.uniform(-0.02, 0.02))
        for b in participants:
            if b == winner:
                amt = base_bid
            else:
                # cover bids: clustered just above the winner, low variance -> classic tell
                amt = base_bid * (1.0 + rng.uniform(0.015, 0.06))
            bid_rows.append({
                "tender_id": tender_id,
                "bidder_id": b,
                "bid_amount_inr_lakh": round(float(amt), 2),
            })
        winner_id = winner
    else:
        n_bidders_here = int(rng.integers(3, 9))
        pool = all_ids
        participants = pyrng.sample(pool, min(n_bidders_here, len(pool)))
        amounts = {}
        for b in participants:
            noise = rng.uniform(-0.12, 0.12)
            amt = base_value * (1.0 + noise)
            amounts[b] = round(float(amt), 2)
            bid_rows.append({
                "tender_id": tender_id,
                "bidder_id": b,
                "bid_amount_inr_lakh": amounts[b],
            })
        winner_id = min(amounts, key=amounts.get)

    tenders_df.loc[row_i, "winning_bidder_id"] = winner_id
    tenders_df.loc[row_i, "number_of_bids_received"] = len(participants)
    tenders_df.loc[row_i, "is_seeded_collusive"] = bool(collusive_tender_flags[row_i])

bids_df = pd.DataFrame(bid_rows)

# mark winner flag on bids
bids_df = bids_df.merge(
    tenders_df[["tender_id", "winning_bidder_id"]], on="tender_id", how="left"
)
bids_df["is_winner"] = bids_df["bidder_id"] == bids_df["winning_bidder_id"]
bids_df = bids_df.drop(columns=["winning_bidder_id"])

# ---------------------------------------------------------------------------
# 5. Ground truth (for evaluating your model only — NOT a model input feature)
# ---------------------------------------------------------------------------
gt_rows = []
for r_idx, members in enumerate(rings):
    for m in members:
        gt_rows.append({"bidder_id": m, "ring_id": r_idx, "ring_size": len(members)})
gt_df = pd.DataFrame(gt_rows)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
bidders_df.to_csv(os.path.join(OUT_DIR, "bidders.csv"), index=False)
tenders_df.to_csv(os.path.join(OUT_DIR, "tenders.csv"), index=False)
bids_df.to_csv(os.path.join(OUT_DIR, "bids.csv"), index=False)
gt_df.to_csv(os.path.join(OUT_DIR, "ground_truth_collusion_rings.csv"), index=False)

print("Bidders:", len(bidders_df))
print("Tenders:", len(tenders_df))
print("Bids (edges):", len(bids_df))
print("Seeded collusive rings:", len(rings), "covering", len(ring_lookup), "bidders")
print("Seeded collusive tenders:", int(collusive_tender_flags.sum()), "of", len(tenders_df))
