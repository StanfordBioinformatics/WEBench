# WHY: Symbolically simplify the entire network using global ReLU identities; no input is evaluated.
import numpy as np, sympy as sp, pickle, time
D = np.load("/work/source_weights.npz")
def exact(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in np.atleast_2d(a)])
nodes = []
lookup = {}
S = sp.zeros(12,13)
for i in range(12): S[i,i+1] = 1
for k in range(1,7):
    P = exact(D[f"W{k}"])*S
    b = D[f"b{k}"]
    for i in range(64): P[i,0] += sp.Rational(float(b[i]))
    rows = []
    new = 0
    for i in range(64):
        form = {j:P[i,j] for j in range(P.cols) if P[i,j] != 0}
        if not form:
            rows.append({})
            continue
        if set(form) == {0}:
            rows.append({0:max(sp.S.Zero, form[0])})
            continue
        first = min(j for j in form if j != 0)
        scale = form[first]
        base = {j:v/scale for j,v in form.items()}
        key = tuple(sorted(base.items()))
        if key not in lookup:
            lookup[key] = len(nodes)
            nodes.append({"layer":k, "row":i, "form":base})
            new += 1
        idx = 13+lookup[key]
        result = {idx:abs(scale)}
        if scale < 0:
            for j,v in base.items():
                result[j] = result.get(j,0) + scale*v
        rows.append(result)
    S = sp.zeros(64, 13+len(nodes))
    for i,row in enumerate(rows):
        for j,v in row.items(): S[i,j] = v
    print("layer",k,"new nodes",new,"total",len(nodes))
out = exact(D["W7"])*S
out[0,0] += sp.Rational(float(D["b7"][0]))
objective = {j:out[0,j] for j in range(out.cols) if out[0,j] != 0}
needed = set()
def visit(j):
    if j < 13 or j-13 in needed: return
    n = j-13
    needed.add(n)
    for q in nodes[n]["form"]: visit(q)
for j in objective: visit(j)
print("OUTPUT", objective)
print("NEEDED NODES",len(needed))
for n in sorted(needed):
    print("R"+str(n), nodes[n])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"nodes":nodes,"objective":objective,"needed":sorted(needed)},f)
