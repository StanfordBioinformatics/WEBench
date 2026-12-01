# WHY: Derive an exact absolute-value representation from weights and obtain LP bounds over whole activation regions.
import numpy as np
from scipy.optimize import linprog
from itertools import product
S = np.load("/work/source_arrays.npz")
W1,b1,W2,b2 = (S[k] for k in ["src_W1","src_b1","src_W2","src_b2"])
lo,hi = S["box_lo"],S["box_hi"]
lb1 = np.maximum(W1,0)@lo + np.minimum(W1,0)@hi + b1
ub1 = np.maximum(W1,0)@hi + np.minimum(W1,0)@lo + b1
print("First preactivation interval bounds:", np.c_[lb1,ub1])
C = np.array([W1[0]/2,W1[7]/4,W1[2]/8,W1[9]/8,W1[6]/4])
d = np.array([b1[0]/2,b1[7]/4,b1[2]/8,b1[9]/8,b1[6]/4])
H = np.zeros((12,5)); D = np.zeros((12,5)); e = np.zeros(12)
groups = [[(0,2),(5,-4)],[(1,-1),(7,4)],[(2,8),(3,-4)],
          [(4,-1),(9,8)],[(6,4),(11,-.5)]]
for j,group in enumerate(groups):
    for i,a in group:
        assert np.array_equal(W1[i],a*C[j]) and b1[i] == a*d[j]
        H[i,j] = abs(a)/2
        D[i] = a*C[j]/2
        e[i] = a*d[j]/2
assert ub1[10] < 0 and lb1[8] > 0
D[8],e[8] = W1[8],b1[8]
P,Q,r = W2@H,W2@D,W2@e+b2
np.set_printoptions(linewidth=200, suppress=True)
print("Core first-layer forms C,d:\n",np.c_[C,d])
print("Second preacts in [abs(core_5), x_5, constant]:\n",np.c_[P,Q,r])
lower = np.full(15,np.inf); upper = np.full(15,-np.inf)
regions = []
for signs in product([-1.,1.], repeat=5):
    signs = np.array(signs)
    A = -signs[:,None]*C; B = signs*d
    if not linprog(np.zeros(5),A_ub=A,b_ub=B,bounds=list(zip(lo,hi)),method="highs").success:
        continue
    M = Q+(P*signs)@C; v = r+(P*signs)@d
    for j in range(15):
        l = linprog(M[j],A_ub=A,b_ub=B,bounds=list(zip(lo,hi)),method="highs")
        u = linprog(-M[j],A_ub=A,b_ub=B,bounds=list(zip(lo,hi)),method="highs")
        assert l.success and u.success
        lower[j] = min(lower[j],l.fun+v[j])
        upper[j] = max(upper[j],-u.fun+v[j])
    regions.append(signs)
print("Feasible first-layer sign regions:",len(regions))
print("Certified second preactivation bounds:\n",np.c_[lower,upper])
np.savez("/work/reduction1.npz",C=C,d=d,H=H,D=D,e=e,P=P,Q=Q,r=r,
         regions=np.array(regions),lower=lower,upper=upper)
