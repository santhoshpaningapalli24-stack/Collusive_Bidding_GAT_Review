"""
Interactive Vis.js Network Graph Generator for ProcureGuard Dashboard
Provides real-time touch/click neighbor highlighting, dark theme styling matching
the dashboard, dynamic collusion risk color coding, and instant dossier inspection.
"""

import json
import networkx as nx
import pandas as pd


def generate_interactive_vis_network_html(
    G: nx.Graph,
    pred_df: pd.DataFrame,
    min_shared_tenders: int = 2,
    filter_suspicious: bool = False,
    container_height: int = 700
) -> str:
    """
    Builds a standalone interactive HTML/JS application using Vis.js.
    When any node is touched/clicked, it immediately illuminates all linked nodes
    and their edges, dims unrelated elements, and shows the collusion dossier.
    """
    # Build fast prediction lookup
    pred_lookup = {}
    if pred_df is not None and len(pred_df) > 0:
        pred_lookup = pred_df.set_index("bidder_id").to_dict(orient="index")

    # Enrich graph nodes
    for n in G.nodes():
        if n in pred_lookup:
            for k, v in pred_lookup[n].items():
                G.nodes[n][k] = v
        else:
            is_col = bool(G.nodes[n].get("is_collusive", False))
            G.nodes[n]["collusion_probability"] = 1.0 if is_col else 0.05
            G.nodes[n]["predicted_collusive"] = 1 if is_col else 0

    # Select nodes to display
    if filter_suspicious:
        display_nodes = [
            n for n in G.nodes()
            if G.nodes[n].get("collusion_probability", 0) >= 0.5 or G.nodes[n].get("is_collusive", False)
        ]
        if len(display_nodes) < 3:
            display_nodes = list(G.nodes())
    else:
        # Include connected nodes and any flagged nodes
        display_nodes = [
            n for n in G.nodes()
            if G.degree(n) > 0 or G.nodes[n].get("collusion_probability", 0) >= 0.5
        ]
        if len(display_nodes) < 5:
            display_nodes = list(G.nodes())

    subG = G.subgraph(display_nodes)

    # Build node objects for Vis.js with pre-computed partners
    nodes_payload = []
    suspicious_count = 0
    clean_count = 0
    cartel_count = 0

    for n in subG.nodes():
        d = subG.nodes[n]
        prob = float(d.get("collusion_probability", 0.05))
        is_susp = prob >= 0.5
        if is_susp:
            suspicious_count += 1
        else:
            clean_count += 1

        ring_id = int(d.get("ring_id", -1))
        if ring_id >= 0:
            cartel_count += 1
        ring_text = f"Cartel Ring #{ring_id}" if ring_id >= 0 else "Legitimate / None"

        b_name = str(d.get("bidder_name", n))
        district = str(d.get("registered_district", "Karnataka"))
        bids_count = int(d.get("bid_count", 0))
        wins_count = int(d.get("win_count", 0))
        win_rate = float(d.get("win_rate", 0.0))
        avg_ratio = float(d.get("avg_bid_ratio", 1.0))
        deg = subG.degree(n)

        # Pre-compute exact partners list from subG so JS never misses any
        partners_list = []
        for nb in sorted(subG.neighbors(n), key=lambda x: -float(subG.nodes[x].get("collusion_probability", 0.0))):
            nb_d = subG.nodes[nb]
            nb_prob = float(nb_d.get("collusion_probability", 0.05))
            shared_cnt = int(subG[n][nb].get("shared_tenders", 1))
            nb_ring = int(nb_d.get("ring_id", -1))
            partners_list.append({
                "id": str(nb),
                "fullName": str(nb_d.get("bidder_name", nb)),
                "district": str(nb_d.get("registered_district", "Karnataka")),
                "prob": round(nb_prob, 4),
                "riskPct": f"{nb_prob:.1%}",
                "isSuspicious": bool(nb_prob >= 0.5),
                "sharedTenders": shared_cnt,
                "ringId": nb_ring,
                "degree": subG.degree(nb)
            })

        # Dashboard theme color: Red for suspicious, Blue for clean
        bg_color = "#f85149" if is_susp else "#388bfd"
        border_color = "#ff7b72" if is_susp else "#79c0ff"

        node_obj = {
            "id": str(n),
            "label": b_name[:16] + ("…" if len(b_name) > 16 else ""),
            "fullName": b_name,
            "district": district,
            "prob": round(prob, 4),
            "riskPct": f"{prob:.1%}",
            "isSuspicious": is_susp,
            "bidCount": bids_count,
            "winCount": wins_count,
            "winRate": f"{win_rate:.1%}",
            "avgBidRatio": f"{avg_ratio:.2f}",
            "ringId": ring_id,
            "ringText": ring_text,
            "degree": deg,
            "partners": partners_list,
            "size": 15 + min(20, wins_count * 2),
            "color": {
                "background": bg_color,
                "border": border_color,
                "highlight": {"background": "#ffffff", "border": bg_color},
                "hover": {"background": "#ffffff", "border": bg_color}
            },
            "font": {
                "color": "#c9d1d9",
                "size": 11,
                "face": "Segoe UI, -apple-system, sans-serif",
                "strokeWidth": 2,
                "strokeColor": "#0d1117"
            }
        }
        nodes_payload.append(node_obj)

    # Build edge objects for Vis.js
    edges_payload = []
    for u, v, edata in subG.edges(data=True):
        st_count = int(edata.get("shared_tenders", 1))
        spread = float(edata.get("mean_bid_spread", 0.0))
        edges_payload.append({
            "id": f"{u}__{v}",
            "from": str(u),
            "to": str(v),
            "sharedTenders": st_count,
            "spread": round(spread, 3),
            "width": max(1.2, min(5.0, 1.0 + st_count * 0.8)),
            "color": {
                "color": "rgba(110, 125, 145, 0.35)",
                "highlight": "#f0883e",
                "hover": "#f0883e"
            },
            "title": f"Co-bid in {st_count} tenders (Spread: {spread:.2f})"
        })

    # Build datalist options and select dropdown options
    datalist_options = []
    select_options = [f'<option value="">-- Choose Any Firm ({len(nodes_payload)} Total) --</option>']
    for n_item in sorted(nodes_payload, key=lambda x: x["fullName"].lower()):
        tag = "🔴" if n_item["isSuspicious"] else "🔵"
        datalist_options.append(f'<option value="{n_item["fullName"]} ({n_item["id"]})">')
        select_options.append(f'<option value="{n_item["id"]}">{tag} {n_item["fullName"]} ({n_item["id"]}) · {n_item["degree"]} links</option>')

    datalist_html = "\n".join(datalist_options)
    select_options_html = "\n".join(select_options)

    nodes_json_str = json.dumps(nodes_payload)
    edges_json_str = json.dumps(edges_payload)

    total_nodes = len(nodes_payload)
    total_edges = len(edges_payload)

    html_code = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Interactive Network Graph</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }}
  body {{
    background-color: #0d1117;
    color: #e6edf3;
    overflow-x: hidden;
    padding: 4px;
  }}
  /* Header Guide Banner */
  .guide-banner {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 10px 16px;
    margin-bottom: 10px;
    font-size: 13px;
    color: #8b949e;
  }}
  .guide-banner .tip {{
    color: #e6edf3;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .guide-banner .legend {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 4px;
  }}
  .dot-red {{ background: #f85149; box-shadow: 0 0 6px rgba(248,81,73,0.6); }}
  .dot-blue {{ background: #388bfd; box-shadow: 0 0 6px rgba(56,139,253,0.6); }}
  .dot-orange {{ background: #f0883e; box-shadow: 0 0 6px rgba(240,136,62,0.6); }}
  .dot-white {{ background: #ffffff; box-shadow: 0 0 6px rgba(255,255,255,0.8); }}

  /* Controls Toolbar */
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 10px;
  }}
  .search-box {{
    flex: 1;
    min-width: 200px;
    background: #0d1117;
    border: 1px solid #30363d;
    color: #e6edf3;
    padding: 7px 12px;
    border-radius: 6px;
    font-size: 13px;
    outline: none;
    transition: border-color 0.2s;
  }}
  .search-box:focus {{
    border-color: #58a6ff;
  }}
  .btn {{
    background: #21262d;
    border: 1px solid #30363d;
    color: #c9d1d9;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.2s;
    user-select: none;
  }}
  .btn:hover {{
    background: #30363d;
    color: #ffffff;
    border-color: #8b949e;
  }}
  .btn-active {{
    background: #238636;
    border-color: #2ea043;
    color: #ffffff;
    font-weight: 600;
  }}
  .btn-danger-active {{
    background: #da3633;
    border-color: #f85149;
    color: #ffffff;
    font-weight: 600;
  }}

  /* Graph Canvas Container */
  .graph-wrapper {{
    position: relative;
    border: 1px solid #30363d;
    border-radius: 8px;
    background: #0d1117;
    overflow: hidden;
  }}
  #network-container {{
    width: 100%;
    height: 580px;
    outline: none;
  }}

  /* Floating Quick Info Badge */
  .canvas-status-badge {{
    position: absolute;
    top: 12px;
    left: 14px;
    background: rgba(22, 27, 34, 0.85);
    border: 1px solid #30363d;
    backdrop-filter: blur(8px);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12px;
    color: #8b949e;
    pointer-events: none;
    z-index: 10;
  }}

  /* Dossier Card Container */
  .dossier-card {{
    margin-top: 12px;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px;
    transition: border-color 0.3s;
  }}
  .dossier-card.focused-suspicious {{
    border-color: #f85149;
    box-shadow: 0 0 16px rgba(248, 81, 73, 0.15);
  }}
  .dossier-card.focused-safe {{
    border-color: #388bfd;
    box-shadow: 0 0 16px rgba(56, 139, 253, 0.15);
  }}

  .dossier-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #21262d;
    padding-bottom: 12px;
    margin-bottom: 14px;
  }}
  .firm-title {{
    font-size: 18px;
    font-weight: 700;
    color: #ffffff;
  }}
  .firm-subtitle {{
    font-size: 13px;
    color: #8b949e;
    margin-top: 2px;
  }}

  .risk-badge {{
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.5px;
  }}
  .risk-badge.suspicious {{
    background: rgba(248, 81, 73, 0.18);
    color: #ff7b72;
    border: 1px solid #f85149;
  }}
  .risk-badge.safe {{
    background: rgba(35, 134, 54, 0.2);
    color: #3fb950;
    border: 1px solid #238636;
  }}

  /* Metrics Grid */
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }}
  .metric-item {{
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 6px;
    padding: 10px 12px;
  }}
  .metric-label {{
    font-size: 11px;
    text-transform: uppercase;
    color: #8b949e;
    letter-spacing: 0.5px;
  }}
  .metric-value {{
    font-size: 18px;
    font-weight: 700;
    color: #58a6ff;
    margin-top: 4px;
  }}

  /* Partners Section */
  .partners-header {{
    font-size: 14px;
    font-weight: 600;
    color: #e6edf3;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .partners-list {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 8px;
    max-height: 380px;
    overflow-y: auto;
    padding-right: 4px;
  }}
  .partner-card {{
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 6px;
    padding: 8px 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    cursor: pointer;
    transition: all 0.2s;
  }}
  .partner-card:hover {{
    background: #1c2128;
    border-color: #58a6ff;
    transform: translateY(-1px);
  }}
  .partner-name {{
    font-size: 13px;
    font-weight: 600;
    color: #e6edf3;
  }}
  .partner-district {{
    font-size: 11px;
    color: #8b949e;
  }}
  .partner-stats {{
    text-align: right;
  }}
  .partner-risk-pill {{
    font-size: 11px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .partner-risk-pill.high {{
    background: rgba(248, 81, 73, 0.2);
    color: #ff7b72;
    border: 1px solid rgba(248, 81, 73, 0.5);
  }}
  .partner-risk-pill.low {{
    background: rgba(56, 139, 253, 0.2);
    color: #79c0ff;
    border: 1px solid rgba(56, 139, 253, 0.5);
  }}
  .partner-shared {{
    font-size: 11px;
    color: #8b949e;
    margin-top: 2px;
  }}

  /* Overview Default State */
  .overview-panel {{
    text-align: center;
    padding: 24px 16px;
  }}
  .overview-icon {{
    font-size: 32px;
    margin-bottom: 8px;
  }}
  .overview-title {{
    font-size: 16px;
    font-weight: 600;
    color: #e6edf3;
  }}
  .overview-desc {{
    font-size: 13px;
    color: #8b949e;
    max-width: 600px;
    margin: 6px auto 14px auto;
  }}
  .overview-pills {{
    display: flex;
    justify-content: center;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .stat-pill {{
    background: #0d1117;
    border: 1px solid #30363d;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 12px;
    color: #c9d1d9;
  }}
  .stat-pill strong {{
    color: #ffffff;
  }}
</style>
</head>
<body>

  <!-- Top Guide Banner -->
  <div class="guide-banner">
    <div class="tip">
      <span>👆 <strong>Touch or Click any node in the graph:</strong> Illuminates that firm and all its linked co-bidding partners, highlights active links, and opens its full collusion dossier.</span>
    </div>
    <div class="legend">
      <span><span class="dot dot-white"></span>Focal Node</span>
      <span><span class="dot dot-red"></span>Suspicious Firm (≥50%)</span>
      <span><span class="dot dot-blue"></span>Clean Firm (<50%)</span>
      <span><span class="dot dot-orange"></span>Active Co-bid Link</span>
    </div>
  </div>

  <!-- Interactive Controls Toolbar -->
  <div class="toolbar">
    <div style="display: flex; gap: 8px; flex: 1; min-width: 320px;">
      <input
        list="firmList"
        type="text"
        id="firmSearch"
        class="search-box"
        placeholder="🔍 Type or search firm (e.g. Malnad Industries)..."
        oninput="handleSearch(this.value)"
      />
      <datalist id="firmList">
        {datalist_html}
      </datalist>
      <select id="firmDropdown" class="search-box" style="max-width: 260px;" onchange="if(this.value) focusAndHighlightNode(this.value)">
        {select_options_html}
      </select>
    </div>
    <button class="btn btn-active" id="btn-all" onclick="filterView('all')">
      All Firms ({total_nodes})
    </button>
    <button class="btn" id="btn-susp" onclick="filterView('suspicious')">
      🔴 Suspicious Only ({suspicious_count})
    </button>
    <button class="btn" id="btn-cartel" onclick="filterView('cartel')">
      🎯 Cartel Rings ({cartel_count})
    </button>
    <button class="btn" onclick="resetGraphView()">
      🔄 Reset View
    </button>
    <button class="btn" id="btn-physics" onclick="togglePhysics()">
      ▶️ Float Layout
    </button>
  </div>

  <!-- Network Canvas -->
  <div class="graph-wrapper">
    <div class="canvas-status-badge" id="canvas-status">
      Network: {total_nodes} Firms · {total_edges} Co-bidding Edges · Ready (Locked)
    </div>
    <div id="network-container"></div>
  </div>

  <!-- Dynamic Dossier / Inspector Panel -->
  <div class="dossier-card" id="dossier-panel">
    <div class="overview-panel" id="overview-view">
      <div class="overview-icon">🕸️</div>
      <div class="overview-title">Co-Bidding Network Explorer</div>
      <div class="overview-desc">
        Touch or click any contractor node directly in the graph above, or pick a firm from the dropdown. The selected firm and all of its co-bidding partners will illuminate with their full cartel risk scores and shared tender relationships.
      </div>
      <div class="overview-pills">
        <span class="stat-pill">Total Visible Firms: <strong>{total_nodes}</strong></span>
        <span class="stat-pill">🔴 Suspicious Bidders: <strong style="color:#ff7b72;">{suspicious_count}</strong></span>
        <span class="stat-pill">🔵 Legitimate Bidders: <strong style="color:#79c0ff;">{clean_count}</strong></span>
        <span class="stat-pill">🔗 Co-bidding Ties: <strong>{total_edges}</strong></span>
      </div>
    </div>

    <!-- Active Node Inspection Template (Populated by JS) -->
    <div id="inspection-view" style="display: none;"></div>
  </div>

<script>
  // Raw Data from Python
  const allNodesData = {nodes_json_str};
  const allEdgesData = {edges_json_str};

  const nodeMap = new Map();
  allNodesData.forEach(n => nodeMap.set(n.id, n));

  // Initialize Vis.js Datasets
  const nodesDataSet = new vis.DataSet(allNodesData.map(n => ({{
    id: n.id,
    label: n.label,
    size: n.size,
    color: n.color,
    font: n.font,
    borderWidth: 1.5,
    title: `<b>${{n.fullName}}</b><br>ID: ${{n.id}}<br>District: ${{n.district}}<br><b>Suspicion Risk: ${{n.riskPct}}</b><br>Bids: ${{n.bidCount}} | Wins: ${{n.winCount}}<br>Partners: ${{n.partners ? n.partners.length : n.degree}}<br>${{n.ringText}}`
  }})));

  const edgesDataSet = new vis.DataSet(allEdgesData.map(e => ({{
    id: e.id,
    from: e.from,
    to: e.to,
    width: e.width,
    color: e.color,
    title: e.title
  }})));

  const container = document.getElementById('network-container');
  const data = {{ nodes: nodesDataSet, edges: edgesDataSet }};

  const options = {{
    nodes: {{
      shape: 'dot',
      scaling: {{ min: 10, max: 35 }},
      shadow: false,
      borderWidth: 2,
      borderWidthSelected: 4
    }},
    edges: {{
      smooth: {{ type: 'continuous', roundness: 0.15 }},
      selectionWidth: 3.2,
      hoverWidth: 1.2,
      shadow: false
    }},
    physics: {{
      enabled: true,
      solver: 'forceAtlas2Based',
      forceAtlas2Based: {{
        gravitationalConstant: -35,
        centralGravity: 0.008,
        springLength: 95,
        springConstant: 0.06,
        damping: 0.9,
        avoidOverlap: 0.6
      }},
      stabilization: {{
        enabled: true,
        iterations: 150,
        updateInterval: 25,
        fit: true
      }}
    }},
    interaction: {{
      hover: true,
      hoverConnectedEdges: false,  // CRITICAL: Do NOT recalculate/wobble all edges on mouse cursor move!
      tooltipDelay: 150,
      hideEdgesOnDrag: true,
      zoomView: true,
      dragView: true,
      multiselect: false
    }}
  }};

  const network = new vis.Network(container, data, options);

  let selectedNodeId = null;
  let physicsEnabled = false;
  let currentFilter = 'all';

  // CRITICAL: Once initial layout settles, freeze physics completely!
  // This locks nodes firmly in place, completely eliminating cursor shaking, glitching, and circling.
  network.once("stabilizationIterationsDone", function() {{
    network.setOptions({{ physics: {{ enabled: false }} }});
    physicsEnabled = false;
    const btn = document.getElementById('btn-physics');
    if (btn) {{
      btn.innerText = '▶️ Float Layout';
      btn.style.color = '#8b949e';
    }}
    const badge = document.getElementById('canvas-status');
    if (badge && !selectedNodeId) {{
      badge.innerHTML = `Network: ${{allNodesData.length}} Firms · ${{allEdgesData.length}} Co-bidding Edges · Ready (Locked)`;
    }}
  }});

  network.on("stabilizationProgress", function(params) {{
    const progress = Math.round((params.iterations / params.total) * 100);
    const badge = document.getElementById('canvas-status');
    if (badge && !selectedNodeId) {{
      badge.innerHTML = `Stabilizing Layout: ${{progress}}% ...`;
    }}
  }});

  // ==========================================
  // CLICK & TOUCH INTERACTION: HIGHLIGHT LINKED NODES
  // ==========================================
  network.on("click", function(params) {{
    if (params.nodes && params.nodes.length > 0) {{
      focusAndHighlightNode(params.nodes[0]);
    }} else {{
      resetGraphView();
    }}
  }});

  network.on("selectNode", function(params) {{
    if (params.nodes && params.nodes.length > 0) {{
      focusAndHighlightNode(params.nodes[0]);
    }}
  }});

  function focusAndHighlightNode(nodeId) {{
    selectedNodeId = nodeId;
    const focal = nodeMap.get(nodeId);
    if (!focal) return;

    // Sync dropdown and search input
    const dropdown = document.getElementById('firmDropdown');
    if (dropdown) dropdown.value = nodeId;
    const searchBox = document.getElementById('firmSearch');
    if (searchBox && searchBox.value !== focal.fullName) {{
      searchBox.value = focal.fullName;
    }}

    // Direct pre-computed connected partners from Python (ensures 100% complete partner count)
    const partners = focal.partners || [];
    const connectedNodeIds = new Set(partners.map(p => p.id));
    connectedNodeIds.add(nodeId);

    // Direct edge lookup
    const connectedEdgeIds = new Set();
    allEdgesData.forEach(e => {{
      if (e.from === nodeId || e.to === nodeId) {{
        connectedEdgeIds.add(e.id);
      }}
    }});

    // 1. Update nodes: Highlight focal & connected neighbors, dim all others
    const updatedNodes = [];
    allNodesData.forEach(n => {{
      if (n.id === nodeId) {{
        // Focal touched node
        updatedNodes.push({{
          id: n.id,
          size: 32,
          borderWidth: 4,
          color: {{
            background: '#ffffff',
            border: '#f0883e',
            highlight: {{ background: '#ffffff', border: '#f0883e' }}
          }},
          font: {{
            color: '#ffffff',
            size: 14,
            strokeWidth: 3,
            strokeColor: '#000000',
            face: 'Segoe UI, sans-serif'
          }},
          opacity: 1.0
        }});
      }} else if (connectedNodeIds.has(n.id)) {{
        // Connected partner node
        const bg = n.isSuspicious ? '#f85149' : '#388bfd';
        const border = n.isSuspicious ? '#ff7b72' : '#79c0ff';
        updatedNodes.push({{
          id: n.id,
          size: 22,
          borderWidth: 2.5,
          color: {{
            background: bg,
            border: border,
            highlight: {{ background: '#ffffff', border: bg }}
          }},
          font: {{
            color: border,
            size: 12,
            strokeWidth: 2,
            strokeColor: '#0d1117',
            face: 'Segoe UI, sans-serif'
          }},
          opacity: 1.0
        }});
      }} else {{
        // Unconnected node: dimmed
        updatedNodes.push({{
          id: n.id,
          size: 8,
          borderWidth: 0,
          color: {{
            background: 'rgba(55, 68, 82, 0.25)',
            border: 'rgba(55, 68, 82, 0.1)'
          }},
          font: {{ size: 0 }},
          opacity: 0.14
        }});
      }}
    }});
    nodesDataSet.update(updatedNodes);

    // 2. Update edges: Highlight active connections in glowing orange
    const updatedEdges = [];
    allEdgesData.forEach(e => {{
      if (connectedEdgeIds.has(e.id)) {{
        updatedEdges.push({{
          id: e.id,
          color: {{ color: '#f0883e', highlight: '#ffaa44', opacity: 1.0 }},
          width: 3.5,
          shadow: false
        }});
      }} else {{
        updatedEdges.push({{
          id: e.id,
          color: {{ color: 'rgba(40, 50, 62, 0.08)', opacity: 0.08 }},
          width: 0.8,
          shadow: false
        }});
      }}
    }});
    edgesDataSet.update(updatedEdges);

    // 3. Update Status Badge
    document.getElementById('canvas-status').innerHTML =
      `Selected: <strong>${{focal.fullName}}</strong> (${{focal.riskPct}} Risk) · <strong>${{partners.length}}</strong> Linked Co-Bidders Highlighted`;

    // 4. Render Dossier with full partners list
    renderDossier(focal, partners);

    // 5. Smoothly center on neighborhood
    network.focus(nodeId, {{
      scale: 1.15,
      animation: {{ duration: 550, easingFunction: 'easeInOutQuad' }}
    }});
  }}

  // ==========================================
  // RESET VIEW
  // ==========================================
  function resetGraphView() {{
    selectedNodeId = null;
    document.getElementById('firmSearch').value = '';
    const dropdown = document.getElementById('firmDropdown');
    if (dropdown) dropdown.value = '';

    // Restore all nodes
    nodesDataSet.update(allNodesData.map(n => ({{
      id: n.id,
      label: n.label,
      size: n.size,
      color: n.color,
      font: n.font,
      borderWidth: 1.5,
      opacity: 1.0
    }})));

    // Restore all edges
    edgesDataSet.update(allEdgesData.map(e => ({{
      id: e.id,
      width: e.width,
      color: e.color,
      shadow: false
    }})));

    // Restore Overview Dossier
    document.getElementById('overview-view').style.display = 'block';
    document.getElementById('inspection-view').style.display = 'none';
    const panel = document.getElementById('dossier-panel');
    panel.className = 'dossier-card';

    document.getElementById('canvas-status').innerHTML =
      `Network: ${{allNodesData.length}} Firms · ${{allEdgesData.length}} Co-bidding Edges · Ready (Locked)`;

    network.fit({{ animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
  }}

  // ==========================================
  // DOSSIER CARD RENDERER
  // ==========================================
  function renderDossier(focal, partners) {{
    const overviewDiv = document.getElementById('overview-view');
    const inspectDiv = document.getElementById('inspection-view');
    const panel = document.getElementById('dossier-panel');

    overviewDiv.style.display = 'none';
    inspectDiv.style.display = 'block';

    panel.className = focal.isSuspicious ? 'dossier-card focused-suspicious' : 'dossier-card focused-safe';

    const riskBadgeClass = focal.isSuspicious ? 'risk-badge suspicious' : 'risk-badge safe';
    const riskBadgeText = focal.isSuspicious
      ? `🔴 HIGH RISK (${{focal.riskPct}}) — SUSPICIOUS CARTEL`
      : `🟢 LOW RISK (${{focal.riskPct}}) — LEGITIMATE FIRM`;

    // Build partner cards HTML
    let partnersHtml = '';
    if (!partners || partners.length === 0) {{
      partnersHtml = '<div style="color:#8b949e; font-size:13px; padding:8px 0;">No direct co-bidding ties in this filtered view.</div>';
    }} else {{
      partners.forEach(nb => {{
        const isSameRing = (nb.ringId === focal.ringId && nb.ringId >= 0);
        const ringTag = isSameRing
          ? '<span style="color:#ff7b72; font-weight:600;"> · 🔴 Same Ring</span>'
          : '';
        const pillClass = nb.isSuspicious ? 'partner-risk-pill high' : 'partner-risk-pill low';

        partnersHtml += `
          <div class="partner-card" onclick="focusAndHighlightNode('${{nb.id}}')">
            <div>
              <div class="partner-name">${{nb.fullName}}</div>
              <div class="partner-district">${{nb.district}} · ID: ${{nb.id}}${{ringTag}}</div>
            </div>
            <div class="partner-stats">
              <span class="${{pillClass}}">${{nb.riskPct}}</span>
              <div class="partner-shared">${{nb.sharedTenders}} shared tenders</div>
            </div>
          </div>
        `;
      }});
    }}

    inspectDiv.innerHTML = `
      <div class="dossier-header">
        <div>
          <div class="firm-title">${{focal.fullName}}</div>
          <div class="firm-subtitle">Bidder ID: <strong>${{focal.id}}</strong> &nbsp;·&nbsp; District: <strong>${{focal.district}}</strong> &nbsp;·&nbsp; ${{focal.ringText}}</div>
        </div>
        <div>
          <span class="${{riskBadgeClass}}">${{riskBadgeText}}</span>
        </div>
      </div>

      <div class="metrics-grid">
        <div class="metric-item">
          <div class="metric-label">Bids Submitted</div>
          <div class="metric-value">${{focal.bidCount}}</div>
        </div>
        <div class="metric-item">
          <div class="metric-label">Tenders Won</div>
          <div class="metric-value" style="color: ${{focal.winCount > 0 ? '#3fb950' : '#8b949e'}};">
            ${{focal.winCount}} <span style="font-size:12px; font-weight:normal;">(${{focal.winRate}})</span>
          </div>
        </div>
        <div class="metric-item">
          <div class="metric-label">Avg Bid Ratio</div>
          <div class="metric-value" style="color: ${{focal.isSuspicious ? '#ff7b72' : '#58a6ff'}};">
            ${{focal.avgBidRatio}}
          </div>
        </div>
        <div class="metric-item">
          <div class="metric-label">Co-Bid Partners</div>
          <div class="metric-value" style="color: #f0883e;">${{partners.length}}</div>
        </div>
        <div class="metric-item">
          <div class="metric-label">Cartel Ring</div>
          <div class="metric-value" style="color: ${{focal.ringId >= 0 ? '#f85149' : '#8b949e'}};">
            ${{focal.ringId >= 0 ? '#' + focal.ringId : 'None'}}
          </div>
        </div>
      </div>

      <div class="partners-header">
        <span>🔗 Connected Co-Bidding Partners (${{partners.length}})</span>
        <span style="font-size:12px; color:#8b949e; font-weight:normal;">Click any partner below to jump to and highlight them</span>
      </div>
      <div class="partners-list" style="max-height: 380px;">
        ${{partnersHtml}}
      </div>
    `;
  }}

  // ==========================================
  // SEARCH & FILTER
  // ==========================================
  function handleSearch(query) {{
    const q = query.trim().toLowerCase();
    if (!q) {{
      resetGraphView();
      return;
    }}
    // 1. Exact ID match (e.g. BDR0203)
    let match = allNodesData.find(n => n.id.toLowerCase() === q);
    // 2. Extract ID from datalist format "Malnad Industries LLP (BDR0203)"
    if (!match) {{
      const idMatch = query.match(/\\((BDR\\d+)\\)/i);
      if (idMatch) {{
        match = allNodesData.find(n => n.id.toLowerCase() === idMatch[1].toLowerCase());
      }}
    }}
    // 3. Exact full name match
    if (!match) {{
      match = allNodesData.find(n => n.fullName.toLowerCase() === q);
    }}
    // 4. Name prefix match
    if (!match) {{
      match = allNodesData.find(n => n.fullName.toLowerCase().startsWith(q));
    }}
    // 5. Contains match prioritizing full name
    if (!match) {{
      match = allNodesData.find(n => n.fullName.toLowerCase().includes(q) || n.id.toLowerCase().includes(q));
    }}
    if (match) {{
      focusAndHighlightNode(match.id);
    }}
  }}

  function filterView(mode) {{
    currentFilter = mode;
    document.getElementById('btn-all').className = mode === 'all' ? 'btn btn-active' : 'btn';
    document.getElementById('btn-susp').className = mode === 'suspicious' ? 'btn btn-danger-active' : 'btn';
    document.getElementById('btn-cartel').className = mode === 'cartel' ? 'btn btn-active' : 'btn';

    if (mode === 'all') {{
      nodesDataSet.update(allNodesData.map(n => ({{ id: n.id, hidden: false }})));
    }} else if (mode === 'suspicious') {{
      nodesDataSet.update(allNodesData.map(n => ({{ id: n.id, hidden: !n.isSuspicious }})));
    }} else if (mode === 'cartel') {{
      nodesDataSet.update(allNodesData.map(n => ({{ id: n.id, hidden: n.ringId < 0 }})));
    }}
    network.fit({{ animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
  }}

  function togglePhysics() {{
    physicsEnabled = !physicsEnabled;
    network.setOptions({{ physics: {{ enabled: physicsEnabled }} }});
    const btn = document.getElementById('btn-physics');
    if (physicsEnabled) {{
      btn.innerText = '⚡ Float Active';
      btn.style.color = '#f0883e';
      setTimeout(() => {{
        if (physicsEnabled) {{
          physicsEnabled = false;
          network.setOptions({{ physics: {{ enabled: false }} }});
          btn.innerText = '▶️ Float Layout';
          btn.style.color = '#8b949e';
        }}
      }}, 3500);
    }} else {{
      btn.innerText = '▶️ Float Layout';
      btn.style.color = '#8b949e';
    }}
  }}
</script>
</body>
</html>
"""
    return html_code
