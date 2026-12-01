# WHY: Apply a symbolic coordinate rescaling to the weights, not a network execution.
import numpy as np
import sympy as sp
import networkx as nx

names = ["A", "e_carry", "D", "g_D", "B", "g_Bzero", "d_carry",
         "c_top", "c_zero", "b_top", "a_zero", "f_carry",
         "g_Azero", "g_E", "E", "a_top", "F", "C", "b_zero"]
s = list(map(sp.Rational, [1, sp.Rational(1,32), sp.Rational(1,32), 1, 16,
                           32, 16, sp.Rational(1,4), 32, sp.Rational(1,16),
                           4, 32, sp.Rational(1,8), 2, 32,
                           sp.Rational(1,8), 1, sp.Rational(1,2),
                           sp.Rational(1,4)]))
M = sp.Matrix([[sp.Rational(float(x)) for x in row] for row in W["W"]])
b = sp.Matrix([sp.Rational(float(x)) for x in W["b"]])
V = sp.Matrix([[sp.Rational(float(x)) for x in row] for row in W["V"]])
initial = sp.Matrix([sp.Rational(float(x)) for x in W["h0"]])
S = sp.diag(*s)
N, d = S*M*S.inv(), S*b
variables = sp.Matrix(sp.symbols(" ".join(names)))
for i in range(19):
    print(f"{names[i]}' = relu({sp.expand((N*variables+d)[i])})")
print("Readout coefficients:", V*S.inv())
print("Readout offsets:", W["c"])
print("Rescaled supplied initial coordinates:",
      dict(zip(names, list(S*initial))))
G = nx.DiGraph()
G.add_nodes_from(range(19))
G.add_edges_from((j,i) for i in range(19) for j in range(19) if N[i,j])
print("Strongly connected components:",
      [[names[i] for i in sorted(comp)] for comp in nx.strongly_connected_components(G)])
