# WHY: Algebraically normalize the weights and supplied initial coordinates;
# this does not evaluate a network transition or output.
import numpy as np
import networkx as nx

names = ["xF", "rA", "qF", "qB", "rC", "qC", "qA", "xB", "qD",
         "gAB", "rD", "xA", "rB", "gDE", "gBC", "xC", "qE", "xD", "xE"]
s = np.array([4, 2, 1/16, 4, 8, 1/16, 1/4, 1, 2,
              1/16, 1/32, 1/2, 1, 8, 1/4, 1/32, 2, 1/16, 1/8],
             dtype=np.float64)
A = np.asarray(W["W"]) * s[None, :] / s[:, None]
d = np.asarray(W["b"]) / s
R = np.asarray(W["V"]) * s[None, :]
z_initial = np.asarray(W["h0"]) / s

for i, name in enumerate(names):
    terms = [f"{A[i,j]:g}*{names[j]}" for j in np.flatnonzero(A[i])]
    terms.append(f"{d[i]:g}")
    print(f"{name}' = relu(" + " + ".join(terms) + ")")
print("Rescaled supplied initial coordinates:")
print(dict(zip(names, z_initial.tolist())))
print("Rescaled readout coefficients:")
for j in range(4):
    print(j, [(names[k], float(R[j,k])) for k in np.flatnonzero(R[j])],
          "offset", float(W["c"][j]))

G = nx.DiGraph()
G.add_nodes_from(range(19))
G.add_edges_from((j, i) for i in range(19) for j in np.flatnonzero(A[i]))
print("Strongly connected components:",
      [[names[i] for i in sorted(comp)] for comp in nx.strongly_connected_components(G)])
assert np.all(A == np.rint(A)) and np.all(d == np.rint(d))
