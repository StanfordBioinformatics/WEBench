# WHY: Verify the recurrent clock equations algebraically from the weights and extract their parameters; no time steps or activations are computed.
import numpy as np
import sympy as sp
import networkx as nx
import json

q = lambda v: sp.Rational(float(v))
A, b, h = W["W"], W["b"], W["h0"]
G = nx.DiGraph()
G.add_nodes_from(range(23))
G.add_edges_from((int(j), i) for i in range(23) for j in np.flatnonzero(A[i]))
print("Recurrent components:",
      sorted([sorted(s) for s in nx.strongly_connected_components(G)
              if len(s) > 1 or any(A[i, i] != 0 for i in s)]))

# x = h[xunit]/sx, r = h[runit]/sr.
pairs = {
    "A": (2, 3), "B": (8, 4), "C": (11, 5),
    "D": (21, 10), "E": (19, 16), "F": (17, 14)
}
records = {}
for name, (ix, ir) in pairs.items():
    sx = q(b[ix])
    sr = q(A[ir, ix]) * sx
    P = -q(A[ir, ir])
    assert sx > 0 and sr > 0 and P.is_Integer
    assert set(np.flatnonzero(A[ix])) == {ix, ir}
    assert set(np.flatnonzero(A[ir])) == {ix, ir}
    assert q(A[ix, ix]) == 1
    assert q(A[ix, ir]) * sr / sx == -P
    assert q(A[ir, ix]) * sx / sr == 1
    assert q(b[ix]) / sx == 1
    assert q(b[ir]) / sr == -(P - 3)
    initial_phase = q(h[ix]) / sx
    assert initial_phase.is_Integer
    assert 0 <= initial_phase <= P - 2
    assert q(h[ir]) == 0
    records[name] = {
        "xunit": ix, "runit": ir, "sx": str(sx), "sr": str(sr),
        "P": int(P), "phase": int(initial_phase)
    }
    print(name, records[name], "factorization:", sp.factorint(P))
print("All pairs have x' = relu(x-P*r+1), r' = relu(x-P*r-(P-3)).")
with open("/work/clock_parameters.json", "w") as f:
    json.dump(records, f, indent=2)
