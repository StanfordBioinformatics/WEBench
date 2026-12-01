# WHY: Inspect all nonzero weights per unit and compute SCCs of the dependency graph of W to identify each component and power-of-two scale factors.
import numpy as np
import networkx as nx

Wm = W['W']
Um = W['U']
bm = W['b']
Vm = W['V']
cm = W['c']

print("c =", cm)
print("\nUnits summary:")
for i in range(52):
    u_nz = [(k, float(Um[i, k])) for k in range(3) if Um[i, k] != 0]
    w_in = [(j, float(Wm[i, j])) for j in range(52) if Wm[i, j] != 0]
    v_out = [(k, float(Vm[k, i])) for k in range(4) if Vm[k, i] != 0]
    print(f"u{i:02d}: b={float(bm[i]):g} | U={u_nz} | W_in={w_in} | V_out={v_out}")

# Build directed graph j -> i if W[i, j] != 0 (information flows from j to i)
G = nx.DiGraph()
G.add_nodes_from(range(52))
for i in range(52):
    for j in range(52):
        if Wm[i, j] != 0:
            G.add_edge(j, i, weight=float(Wm[i, j]))

sccs = list(nx.strongly_connected_components(G))
cond = nx.condensation(G, sccs)
topo = list(nx.topological_sort(cond))
print("\nSCCs in topological order (source -> sink):")
for cid in topo:
    nodes = sorted(cond.nodes[cid]['members'])
    # check if any U input enters this SCC
    u_cols = sorted(set(k for n in nodes for k in range(3) if Um[n, k] != 0))
    preds = [sorted(cond.nodes[p]['members']) for p in cond.predecessors(cid)]
    print(f"  SCC {cid} (size {len(nodes)}): {nodes} | U_cols={u_cols} | from SCCs={preds}")
