# WHY: Reconstruct the source's semantics from the verified recurrences and check
# them against all probe sequences (allowed: analysis of weight-derived recurrences
# verified against EXECUTE results).
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,n = S.shape
prev = np.zeros((k,n)); ok = True
for t in range(T):
    pred = np.maximum(prev @ W.T + X[:,t,:] @ U.T + b, 0.0)
    if np.abs(pred - S[:,t,:]).max() > 1e-9: ok=False; print("mismatch at", t); break
    prev = S[:,t,:]
print("recurrence verified over", T, "steps, all", k, "sequences:", ok)

# Structural summary (from the weights alone)
rows = {}
for i in range(n):
    rows[i] = ([(j,W[i,j]) for j in range(n) if W[i,j]!=0], U[i].copy(), b[i])
# identify FSM units: those reading only sign inputs
print("\nUnits with U on x0/x1 only (FSM):",
      [i for i in range(n) if U[i,2]==0 and (U[i,0]!=0 or U[i,1]!=0) and
       all(j in () for j,_ in rows[i][0])][:20])
