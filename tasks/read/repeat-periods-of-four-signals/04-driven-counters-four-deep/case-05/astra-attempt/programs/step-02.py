# WHY: Algebraically change coordinates in the supplied weights to reveal clock/counter equations; no recurrence is evaluated.
import numpy as np
import sympy as sp
import networkx as nx

names = [
    "E582", "D63a", "C582", "G148", "D63b", "Q63",
    "G164", "E126", "G126", "D63c", "C460", "C148",
    "E63", "E148", "Q460", "C164", "C126", "E164",
    "Gout", "D63d", "D63a_copy", "C63", "E460"
]
scales = [
    16, 32, 4, 2, 4, 8, sp.Rational(1,8), 16, 32,
    sp.Rational(1,8), sp.Rational(1,8), sp.Rational(1,2),
    sp.Rational(1,2), sp.Rational(1,2), sp.Rational(1,8),
    sp.Rational(1,32), sp.Rational(1,2), sp.Rational(1,4),
    sp.Rational(1,4), 2, 32, sp.Rational(1,4), 32
]
M = sp.Matrix(W["W"]).applyfunc(sp.Rational)
b = sp.Matrix(W["b"]).applyfunc(sp.Rational)
V = sp.Matrix(W["V"]).applyfunc(sp.Rational)
c = sp.Matrix(W["c"]).applyfunc(sp.Rational)
S = sp.diag(*scales)
A, d = S.inv()*M*S, S.inv()*b
z = sp.symbols(" ".join(names))
for i in range(23):
    expr = sum(A[i,j]*z[j] for j in range(23)) + d[i]
    print(f"{i:2} {names[i]}' = relu({expr})")
print("Output formulas:")
for j in range(4):
    print(j, sum((V*S)[j,i]*z[i] for i in range(23)) + c[j])
print("Supplied initial values, expressed in these coordinates (not advanced):")
print(dict(zip(names, S.inv()*sp.Matrix(W["h0"]).applyfunc(sp.Rational))))

g = nx.DiGraph()
g.add_nodes_from(range(23))
for i in range(23):
    for j in range(23):
        if M[i,j] != 0:
            g.add_edge(j, i)
print("Recurrent SCCs:", [[names[i] for i in sorted(comp)]
    for comp in nx.strongly_connected_components(g)
    if len(comp)>1 or any(g.has_edge(i,i) for i in comp)])
for out in range(4):
    observed = [i for i in range(23) if V[out,i] != 0]
    ancestors = set(observed)
    for i in observed:
        ancestors.update(nx.ancestors(g, i))
    print("Output", out, "depends on:", [names[i] for i in sorted(ancestors)])
