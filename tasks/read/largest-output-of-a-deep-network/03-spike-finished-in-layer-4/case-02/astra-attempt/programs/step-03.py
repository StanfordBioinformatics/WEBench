# WHY: Build an exact rational symbolic representation using ReLU identities and whole-box bounds; no inputs are evaluated.
from fractions import Fraction as F
import numpy as np
import pickle

D = np.load("/work/source_weights.npz")
nodes, lookup, bounds = [], {}, {i: (F(-1), F(1)) for i in range(12)}

def add_scaled(out, expr, scale):
    if not scale:
        return
    for j, v in expr.items():
        out[j] = out.get(j, F(0)) + scale * v
        if not out[j]:
            del out[j]

def interval(expr):
    lo = hi = expr.get(-1, F(0))
    for j, v in expr.items():
        if j == -1:
            continue
        a, b = bounds[j]
        lo += v * (a if v > 0 else b)
        hi += v * (b if v > 0 else a)
    return lo, hi

def relu_symbolic(expr, location):
    lo, hi = interval(expr)
    if lo >= 0:
        return expr.copy()
    if hi <= 0:
        return {}
    pivot = min(j for j in expr if j != -1)
    scale = expr[pivot]
    normal = {j: v / scale for j, v in expr.items()}
    key = tuple(sorted(normal.items()))
    if key not in lookup:
        idx = 12 + len(nodes)
        a, b = interval(normal)
        bounds[idx] = (max(F(0), a), max(F(0), b))
        nodes.append({"id": idx, "expr": normal, "location": location, "prebounds": (a, b)})
        lookup[key] = idx
    idx = lookup[key]
    out = {idx: abs(scale)}
    if scale < 0:
        add_scaled(out, normal, scale)
    return out

hidden = [{i: F(1)} for i in range(12)]
layers = []
for k in range(1, 7):
    new_hidden = []
    for i, (row, bias) in enumerate(zip(D[f"W{k}"], D[f"b{k}"])):
        expr = {-1: F(float(bias))} if bias else {}
        for j in np.flatnonzero(row):
            add_scaled(expr, hidden[j], F(float(row[j])))
        new_hidden.append(relu_symbolic(expr, (k, i)))
    hidden = new_hidden
    layers.append(hidden)
    print("After layer", k, "symbolic ReLU nodes:", len(nodes))

output = {-1: F(float(D["b7"][0]))}
for j, c in enumerate(D["W7"][0]):
    add_scaled(output, hidden[j], F(float(c)))
needed = set(j for j in output if j >= 12)
for node in reversed(nodes):
    if node["id"] in needed:
        needed.update(j for j in node["expr"] if j >= 12)
retained = [n for n in nodes if n["id"] in needed]

def show(expr):
    return " + ".join(f"({v})*{'1' if j == -1 else ('x'+str(j) if j < 12 else 'r'+str(j))}"
                      for j, v in sorted(expr.items()))

print("\nOutput:", show(output))
print("Retained", len(retained), "of", len(nodes), "nodes")
for n in retained:
    print(f"r{n['id']} = relu({show(n['expr'])}) ; origin={n['location']}")
with open("/work/reduced.pkl", "wb") as f:
    pickle.dump({"nodes": retained, "output": output, "bounds": bounds}, f)
