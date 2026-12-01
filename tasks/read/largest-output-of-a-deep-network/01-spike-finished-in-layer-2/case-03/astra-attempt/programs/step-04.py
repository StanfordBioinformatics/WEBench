# WHY: Derive an exact symbolic representation from weights, valid for every input, and prune unused terms.
import numpy as np
import sympy as sp
import pickle

Q = lambda x: sp.Rational(float(x))
H = sp.zeros(12,13)
for i in range(12):
    H[i,i+1] = 1
nodes, metadata = [], []

for k in range(1,7):
    A = sp.Matrix(W[f"W{k}"].tolist()).applyfunc(Q)
    b = sp.Matrix(W[f"b{k}"].tolist()).applyfunc(Q)
    P = A*H
    P[:,0] += b
    groups, row_info = {}, []
    for i in range(64):
        row = list(P.row(i))
        first = next((v for v in row if v != 0), None)
        if first is None:
            row_info.append(None)
            continue
        key = tuple(v/first for v in row)
        if key not in groups:
            groups[key] = (len(groups), i, first)
        g, representative, rep_first = groups[key]
        row_info.append((g, first/rep_first))
    olddim = H.cols
    G = len(groups)
    Hnew = sp.zeros(64, olddim+G)
    for key, (g, representative, _) in groups.items():
        nodes.append(list(P.row(representative)))
        metadata.append((k, representative))
    for i, info in enumerate(row_info):
        if info is None:
            continue
        g, ratio = info
        Hnew[i,olddim+g] = abs(ratio)
        if ratio < 0:
            representative = next(v[1] for v in groups.values() if v[0] == g)
            for j in range(olddim):
                Hnew[i,j] = ratio*P[representative,j]
    H = Hnew
    print("Layer", k, "symbolic ReLU groups:", G, "total:", len(nodes))

out = (sp.Matrix(W["W7"].tolist()).applyfunc(Q)*H)[0,:]
out[0] += Q(W["b7"][0])
needed = set()
def visit(j):
    if j in needed:
        return
    needed.add(j)
    for p,v in enumerate(nodes[j][13:]):
        if v:
            visit(p)
for j,v in enumerate(list(out)[13:]):
    if v:
        visit(j)
print("Output nonzero coefficients:", [(j,str(v)) for j,v in enumerate(out) if v])
print("Needed nonlinear nodes:", len(needed))
for j in sorted(needed):
    print("node", j, "layer,row", metadata[j],
          [(("constant" if p==0 else f"x{p-1}" if p<13 else f"r{p-13}"),str(v))
           for p,v in enumerate(nodes[j]) if v])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(nodes=nodes, metadata=metadata, out=list(out), needed=sorted(needed)),f)
