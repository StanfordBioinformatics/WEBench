# WHY: Inspect the full sparse structure and SCC graph of W, U, b, V, c to decompose the source network into its functional modules.
import numpy as np
import networkx as nx

Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']
print("c =", cm)

G = nx.DiGraph()
G.add_nodes_from(range(48))
for i in range(48):
    for j in range(48):
        if Wm[i, j] != 0:
            G.add_edge(j, i, w=Wm[i, j])

sccs = list(nx.strongly_connected_components(G))
cond = nx.condensation(G, sccs)
topo_sccs = [sorted(list(sccs[c_idx])) for c_idx in nx.topological_sort(cond)]

print(f"\nFound {len(topo_sccs)} SCCs in topological order:")
for idx, comp in enumerate(topo_sccs):
    u_cols = sorted(set(col for u in comp for col in range(3) if Um[u, col] != 0))
    v_rows = sorted(set(row for u in comp for row in range(4) if Vm[row, u] != 0))
    preds = sorted(set(p for u in comp for p in G.predecessors(u) if p not in comp))
    print(f"SCC {idx:2d} (size {len(comp):2d}): nodes={comp} | U_in={u_cols} | V_out={v_rows} | W_preds={preds}")

print("\n--- Per-unit sparse equations (sorted by SCC topo order) ---")
for idx, comp in enumerate(topo_sccs):
    print(f"\n[SCC {idx}]")
    for i in comp:
        w_terms = [(j, float(Wm[i, j])) for j in range(48) if Wm[i, j] != 0]
        u_terms = [(k, float(Um[i, k])) for k in range(3) if Um[i, k] != 0]
        v_terms = [(r, float(Vm[r, i])) for r in range(4) if Vm[r, i] != 0]
        print(f"  u{i:2d}: b={bm[i]:g} | U={u_terms} | W={w_terms} | V={v_terms}")
