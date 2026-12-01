# WHY: Verify a global algebraic reduction and solve its two branches over the entire input box.
import numpy as np
import sympy as sp
import pickle
from scipy.optimize import linprog

with open("/work/symbolic.pkl","rb") as f:
    S = pickle.load(f)
nodes, out = S["nodes"], S["out"]
leaves = [j for j in S["needed"] if S["metadata"][j][0] == 1]
root = 45
assert len(leaves) == 12
assert all(not any(nodes[j][13:]) for j in leaves)
q = sp.Matrix([-nodes[root][13+j]/2 for j in leaves])
assert all(v > 0 for v in q)
P = sp.Matrix([nodes[j][:13] for j in leaves])
remainder = sp.Matrix(1,13,nodes[root][:13]) - q.T*P
assert all(v == 0 for v in list(remainder)[1:])
radius = remainder[0]

# Collapse only globally nonnegative relay inputs, using ReLU(t*r)=t*r for t>0, r>=0.
gain = out[13+121]
previous = root
for j in [67,86,108,121]:
    nz = [(p,v) for p,v in enumerate(nodes[j]) if v]
    assert len(nz) == 1 and nz[0][0] == 13+previous and nz[0][1] > 0
    gain *= nz[0][1]
    previous = j
assert all(v == 0 for p,v in enumerate(out[13:]) if p != 121)
c = out[0]
a = sp.Matrix(out[1:13])
A, b = P[:,1:], P[:,0]
print("Global identity: y = max(c+a^T*x, c+a^T*x+gain*(radius-sum(q_i*abs(A_i*x+b_i))))")
print("c =", c, "gain =", gain, "radius =", radius)
print("q =", list(q))

af = np.array(a,dtype=float).ravel()
Af = np.array(A,dtype=float)
bf = np.array(b,dtype=float).ravel()
qf = np.array(q,dtype=float).ravel()
objective = np.r_[-af, float(gain)*qf]
Aub = np.block([[Af, -np.eye(12)], [-Af, -np.eye(12)]])
bub = np.r_[-bf, bf]
res = linprog(objective, A_ub=Aub, b_ub=bub,
              bounds=[(-1,1)]*12+[(0,None)]*12, method="highs")
assert res.success, res.message
M_linear = c + sum(abs(v) for v in a)
M_peak = float(c+gain*radius)-res.fun
print("LP status:", res.message)
print("Linear branch maximum:", M_linear, float(M_linear))
print("L1 branch maximum:", M_peak)
print("LP maximiser:", res.x[:12])
print("LP absolute-value slack variables:", res.x[12:])
print("LP inequality duals:", res.ineqlin.marginals)
with open("/work/reduced.pkl","wb") as f:
    pickle.dump(dict(A=A,b=b,a=a,c=c,q=q,gain=gain,radius=radius,
                     lp_x=res.x[:12],lp_max=M_peak,M_linear=M_linear),f)
