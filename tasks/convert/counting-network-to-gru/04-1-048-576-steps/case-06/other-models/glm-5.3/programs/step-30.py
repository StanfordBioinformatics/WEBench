# WHY: Verify the count-level FSM transitions (A,B,C,D) against probe data, compute
# the reachable state space, and check the form of the counter increment inc=A+C.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
def counts(h):
    A = 2*h[...,17] + h[...,18]/8 + h[...,29]/8 + 8*h[...,33]
    B = h[...,5] + h[...,9] + h[...,14] + 8*h[...,35]
    C = 16*h[...,1] + h[...,10]/8 + 4*h[...,22] + h[...,23]/16
    D = h[...,11] + 8*h[...,37] + h[...,38]/2 + h[...,40]/4
    return np.stack([A,B,C,D],-1)
ABCD = counts(S)  # [k,T,4]
print("value check: A values", np.unique(ABCD[...,0]), "B", np.unique(ABCD[...,1]),
      "C", np.unique(ABCD[...,2]), "D", np.unique(ABCD[...,3]))
# transition check
def f1(m,u): return max(m+u/2-1,0)
def f2(m,u): return max(m-u/2-1,0)
def step(st, x0, x1):
    A,B,C,D = st; d = x0-x1; s = x0+x1
    Ap = f1(A,d)+f2(C,s)+f1(D,s)+f2(C,d)
    Bp = f1(A,d)+f2(B,d)+f1(B,s)+f2(A,s)
    Cp = f2(B,s)+f2(D,d)+f1(C,s)+f1(B,s)
    Dp = f1(D,d)+f1(C,d)+f2(A,d)+f2(D,s)
    return (Ap,Bp,Cp,Dp)
ok = True
for i in range(k):
    st = (0,0,0,0)
    for t in range(T):
        st = step(st, X[i,t,0], X[i,t,1])
        if st != tuple(ABCD[i,t].astype(int)):
            ok=False; print("FSM mismatch", i,t, st, ABCD[i,t]); break
    if not ok: break
print("FSM count transition verified:", ok)
# reachable states
from itertools import product
reach = {(0,0,0,0)}
frontier = [(0,0,0,0)]
trans = {}
while frontier:
    st = frontier.pop()
    for (x0,x1) in product([1,-1],repeat=2):
        ns = step(st,x0,x1)
        trans[(st,(x0,x1))] = ns
        if ns not in reach:
            reach.add(ns); frontier.append(ns)
print("num reachable FSM states:", len(reach))
print("states:", sorted(reach))
# inc table
print("\ninc = A+C per (state, combo):")
inc_tab = {}
for st in sorted(reach):
    row = []
    for (x0,x1) in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        ns = trans[(st,(x0,x1))]
        row.append(ns[0]+ns[2])
    inc_tab[st] = row
    print(st, row)
