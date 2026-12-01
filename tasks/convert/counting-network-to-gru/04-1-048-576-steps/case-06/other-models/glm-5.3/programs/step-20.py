# WHY: Fix global dof so descaled unit magnitudes are ~1, using observed state
# magnitudes; then verify dyadic niceness of the descaled circuit.
import numpy as np
from fractions import Fraction as F
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']
n = 42
vals = set()
for denom in (1,2,4,8,16,32,64,128,256):
    for num in range(-64,65): vals.add(F(num,denom))
NICE = np.array(sorted(vals))
def nice(x):
    return (x==0) or (np.abs(NICE-x).min() < 1e-9)
def shift_range(x):
    lo,hi=None,None
    for s in range(-40,41):
        v = x*2.0**s
        if v!=0 and np.abs(NICE-v).min()<1e-9:
            if lo is None: lo=s
            hi=s
    return lo,hi
cons=[]
for i in range(n):
    for j in range(n):
        if W[i,j]!=0:
            lo,hi = shift_range(W[i,j]); cons.append((i,j,lo,hi))
mags = np.maximum(S.max(axis=(0,1)), 1e-3)
k = np.zeros(n)
lam = 0.05
for it in range(400):
    kdes = np.log2(1.0/np.maximum(mags,1e-12))
    k = k + lam*(kdes-k)
    k = np.rint(k)
    changed=False
    for (i,j,lo,hi) in cons:
        diff = k[j]-k[i]
        if diff > hi: k[j] = k[i]+hi; changed=True
        if diff < lo: k[j] = k[i]+lo; changed=True
    if not changed: break
k = np.rint(k).astype(int)
bad=[(i,j,k[j]-k[i],lo,hi) for (i,j,lo,hi) in cons if not (lo<=k[j]-k[i]<=hi)]
print("violations after:", bad)
print("k =", k)
Wd = np.zeros_like(W)
for i in range(n):
    for j in range(n):
        if W[i,j]!=0: Wd[i,j]=W[i,j]*2.0**(k[j]-k[i])
print("\nDescaled circuit:")
for i in range(n):
    ins=[(j,Wd[i,j]) for j in range(n) if Wd[i,j]!=0]
    print(f"ROW {i:2d}: " + " ".join(f"h{j}*{v:.6g}" for j,v in ins) +
      f" | U={U[i,0]*2**-k[i]:.6g},{U[i,1]*2**-k[i]:.6g},{U[i,2]*2**-k[i]:.6g} | b={b[i]*2**-k[i]:.6g}")
print("\ndescaled V:")
for o in range(4):
    print(f"y{o}: " + " ".join(f"h{j}*{V[o,j]*2**k[j]:.6g}" for j in range(n) if V[o,j]!=0))
np.save('/work/k.npy', k)
