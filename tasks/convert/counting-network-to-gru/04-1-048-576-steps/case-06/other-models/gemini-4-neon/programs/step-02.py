# WHY: Print full incoming edges and parameters for all 42 units grouped by SCC in topological order to reverse-engineer the exact hand-built network.
import numpy as np
import networkx as nx

W_mat, U_mat, b_vec, V_mat, c_vec = W["W"], W["U"], W["b"], W["V"], W["c"]
n = W_mat.shape[0]
G = nx.DiGraph()
G.add_nodes_from(range(n))
for i in range(n):
    for j in range(n):
        if W_mat[i, j] != 0:
            G.add_edge(j, i)

sccs = list(nx.strongly_connected_components(G))
cond = nx.condensation(G, sccs)
topo = list(nx.topological_sort(cond))

for idx in topo:
    members = sorted(cond.nodes[idx]["members"])
    print(f"=== SCC {idx} (size {len(members)}): {members} ===")
    for i in members:
        in_edges = [(j, W_mat[i, j]) for j in range(n) if W_mat[i, j] != 0]
        u_str = ", ".join(f"{U_mat[i, k]:g}*x[{k}]" for k in range(3) if U_mat[i, k] != 0)
        w_str = ", ".join(f"{w:g}*h[{j}]" for j, w in in_edges)
        v_str = ", ".join(f"y[{k}]+={V_mat[k, i]:g}*h[{i}]" for k in range(4) if V_mat[k, i] != 0)
        print(f"  h[{i:2d}] = relu( {w_str} | U: {u_str} | b: {b_vec[i]:g} )")
        if v_str:
            print(f"         -> {v_str}")
