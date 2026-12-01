# WHY: Inspect the preloaded source weights W, U, b, V, c and analyze their graph structure and scaling.
import numpy as np
import networkx as nx
import os

print("Globals with W:", type(W), W.keys() if isinstance(W, dict) else dir(W))
print("/work contents:", os.listdir("/work") if os.path.exists("/work") else "no /work")

if isinstance(W, dict):
    W_mat = W["W"]
    U_mat = W["U"]
    b_vec = W["b"]
    V_mat = W["V"]
    c_vec = W["c"]
else:
    W_mat = W.W
    U_mat = W.U
    b_vec = W.b
    V_mat = W.V
    c_vec = W.c

for name, arr in [("W", W_mat), ("U", U_mat), ("b", b_vec), ("V", V_mat), ("c", c_vec)]:
    print(f"{name}: shape={arr.shape}, dtype={arr.dtype}, nnz={np.count_nonzero(arr)}, min={arr.min()}, max={arr.max()}")

print("\nc =", c_vec)

# Build directed graph: edge j -> i if W_mat[i, j] != 0
n = W_mat.shape[0]
G = nx.DiGraph()
G.add_nodes_from(range(n))
for i in range(n):
    for j in range(n):
        if W_mat[i, j] != 0:
            G.add_edge(j, i, weight=W_mat[i, j])

sccs = list(nx.strongly_connected_components(G))
# Topologically sort condensation graph
cond = nx.condensation(G, sccs)
topo = list(nx.topological_sort(cond))
print(f"\nNumber of SCCs: {len(sccs)}")
for idx in topo:
    members = sorted(cond.nodes[idx]["members"])
    has_self = [m for m in members if W_mat[m, m] != 0]
    u_nz = [m for m in members if np.any(U_mat[m] != 0)]
    u_cols = sorted(set(c for m in members for c in range(3) if U_mat[m, c] != 0))
    v_nz = [m for m in members if np.any(V_mat[:, m] != 0)]
    print(f"SCC {idx:2d} (size {len(members):2d}): {members} | self={has_self} | U_cols={u_cols} | reads_V={len(v_nz)>0}")

print("\nPer-unit U, b, V summary:")
for i in range(n):
    in_deg = np.count_nonzero(W_mat[i, :])
    out_deg = np.count_nonzero(W_mat[:, i])
    print(f"u{i:02d}: in={in_deg:2d} out={out_deg:2d} | U={np.array2string(U_mat[i], precision=4, suppress_small=True):30s} | b={b_vec[i]:10.4g} | V={np.array2string(V_mat[:, i], precision=4, suppress_small=True)}")
