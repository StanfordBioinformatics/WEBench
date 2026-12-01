# WHY: Apply exact algebraic ReLU identities to the weights, producing a globally equivalent symbolic graph, not evaluating inputs.
from fractions import Fraction as F
import numpy as np, pickle
D = np.load("/work/source_weights.npz")
nodes = {}
lookup = {}
next_id = 12
def clean(d):
    return {k:v for k,v in d.items() if v}
def addto(dst, src, scale):
    if scale:
        for k,v in src.items():
            dst[k] = dst.get(k,F(0)) + scale*v
def relu_form(expr):
    global next_id
    expr = clean(expr)
    if not expr:
        return {}
    # All symbolic ReLU variables are globally nonnegative.
    if not any(0<=k<12 for k in expr):
        if all(v>=0 for v in expr.values()):
            return expr
        if all(v<=0 for v in expr.values()):
            return {}
    lead = min(k for k in expr if k != -1) if any(k!=-1 for k in expr) else -1
    m = max(abs(v) for v in expr.values())
    e = m.numerator.bit_length()-m.denominator.bit_length()
    scale = F(2)**e
    if expr[lead]<0:
        scale = -scale
    canon = {k:v/scale for k,v in expr.items()}
    key = tuple(sorted(canon.items()))
    if key not in lookup:
        lookup[key] = next_id
        nodes[next_id] = canon
        next_id += 1
    j = lookup[key]
    result = {j:abs(scale)}
    if scale<0:
        addto(result, canon, scale)
    return clean(result)
h = [{i:F(1)} for i in range(12)]
layer_counts = []
for k in range(1,7):
    A,b = D[f"W{k}"],D[f"b{k}"]
    out=[]
    for i in range(64):
        expr={-1:F(float(b[i]))}
        for j in range(A.shape[1]):
            addto(expr,h[j],F(float(A[i,j])))
        out.append(relu_form(expr))
    h=out
    layer_counts.append(len(nodes))
    print("layer", k, "cumulative symbolic nodes", len(nodes))
y={-1:F(float(D["b7"][0]))}
for j in range(64):
    addto(y,h[j],F(float(D["W7"][0,j])))
y=clean(y)
needed=set()
def visit(expr):
    for j in expr:
        if j>=12 and j not in needed:
            needed.add(j)
            visit(nodes[j])
visit(y)
def fmt(e):
    return " + ".join(f"({v})*{'1' if j==-1 else ('x'+str(j) if j<12 else 'r'+str(j))}" for j,v in sorted(e.items()))
print("OUTPUT:",fmt(y))
print("Relevant nonlinear nodes:",len(needed))
for j in sorted(needed):
    print(f"r{j} = ReLU({fmt(nodes[j])})")
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"nodes":nodes,"output":y,"needed":needed},f)
