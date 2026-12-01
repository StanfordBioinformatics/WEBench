# WHY: Apply an exact coordinate change to the weights, revealing counter and gate equations without evaluating any time step.
import sympy as sp
import json

names = ["G0","XA","XB","RC","RD","RB","G3","QC","XE","XF","QD","QE",
         "XD","QF","QA","GEF","RF","RA","G2","QB","XC","RE","G1"]
scales = list(map(sp.Rational, [
    2,4,4,1,1,0.25,2,2,0.0625,0.0625,8,0.03125,
    0.0625,2,0.0625,8,0.125,4,4,8,2,0.25,4
]))
M = sp.Matrix(W["W"])
bias = sp.Matrix(W["b"])
D = sp.diag(*scales)
A = D.inv() * M * D
d = D.inv() * bias
A = A.applyfunc(sp.Rational)
d = d.applyfunc(sp.Rational)
symbols = sp.symbols(" ".join(names))

for i, name in enumerate(names):
    expr = sum(A[i,j] * symbols[j] for j in range(23)) + d[i]
    print(f"{name}' = relu({expr})")
print("Readout coefficients:", (sp.Matrix(W["V"])*D).applyfunc(sp.Rational))
print("Readout offsets:", W["c"].tolist())

pairs = {
    "A": (1,17), "B": (2,5), "C": (20,3),
    "D": (12,4), "E": (8,21), "F": (9,16)
}
counter_data = {}
for label, (x,r) in pairs.items():
    P = int(-A[x,r])
    assert A[x,x] == 1 and d[x] == 1
    assert A[r,x] == 1 and A[r,r] == -P and d[r] == 3-P
    assert all(A[x,j] == 0 for j in range(23) if j not in (x,r))
    assert all(A[r,j] == 0 for j in range(23) if j not in (x,r))
    # Read the supplied initial coordinates, rather than propagating them.
    phase = sp.Rational(float(W["h0"][x])) / scales[x]
    initial_r = sp.Rational(float(W["h0"][r])) / scales[r]
    assert phase.q == 1 and 0 <= phase < P
    assert initial_r == int(phase == P-1)
    counter_data[label] = {"modulus": P, "initial_phase": int(phase)}
print("Counter moduli and supplied phases:", counter_data)

with open("/work/counter_structure.json", "w") as f:
    json.dump(counter_data, f, indent=2)
