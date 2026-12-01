# WHY: Algebraically reduce the first ReLU layer, then obtain certified LP bounds
# over its activation regions. No network is evaluated at any input.
import numpy as np
from scipy.optimize import linprog
from itertools import product
D = np.load("/work/source_weights.npz")
W1, b1 = D["src_W1"], D["src_b1"]
W2, b2 = D["src_W2"], D["src_b2"]
lo, hi = D["box_lo"], D["box_hi"]
Q = np.array([W1[0]/2, -W1[1], W1[2]/8, -W1[4], W1[6]/4])
q = np.array([b1[0]/2, -b1[1], b1[2]/8, -b1[4], b1[6]/4])
Habs = np.zeros((12,5))
Hlin = np.zeros((12,5))
Hbias = np.zeros(12)
groups = [[(0,2),(5,-4)],[(7,4),(1,-1)],[(2,8),(3,-4)],
          [(9,8),(4,-1)],[(6,4),(11,-.5)]]
for j, group in enumerate(groups):
    for i, k in group:
        assert np.array_equal(W1[i], k*Q[j])
        assert b1[i] == k*q[j]
        Habs[i,j] = abs(k)/2
        Hlin[i] = k*Q[j]/2
        Hbias[i] = k*q[j]/2
def affine_box(a,b):
    return (np.minimum(a*lo,a*hi).sum()+b,
            np.maximum(a*lo,a*hi).sum()+b)
print("First-layer unit 8 bounds:", affine_box(W1[8],b1[8]))
print("First-layer unit 10 bounds:", affine_box(W1[10],b1[10]))
assert affine_box(W1[8],b1[8])[0] >= 0
assert affine_box(W1[10],b1[10])[1] <= 0
Hlin[8], Hbias[8] = W1[8], b1[8]
U, T, t = W2@Habs, W2@Hlin, W2@Hbias+b2
print("Canonical affine forms Q,q:\n",Q,"\n",q)
print("Layer-2 coefficients on |Qx+q|:\n",U)
print("Layer-2 linear coefficients:\n",T)
print("Layer-2 constants:\n",t)
lower, upper = np.full(15,np.inf), np.full(15,-np.inf)
regions = []
for signs in product([-1.,1.],repeat=5):
    s = np.array(signs)
    Aub, bub = -s[:,None]*Q, s*q
    feasible = linprog(np.zeros(5), A_ub=Aub,b_ub=bub,
                       bounds=list(zip(lo,hi)),method="highs")
    if not feasible.success:
        assert feasible.status == 2
        continue
    C = U@(s[:,None]*Q)+T
    d = U@(s*q)+t
    for j in range(15):
        rmin = linprog(C[j],A_ub=Aub,b_ub=bub,bounds=list(zip(lo,hi)),method="highs")
        rmax = linprog(-C[j],A_ub=Aub,b_ub=bub,bounds=list(zip(lo,hi)),method="highs")
        assert rmin.success and rmax.success
        lower[j] = min(lower[j],rmin.fun+d[j])
        upper[j] = max(upper[j],-rmax.fun+d[j])
    regions.append(s)
print("Feasible first-layer sign regions:",len(regions))
print("Second-layer preactivation bounds:")
for j in range(15):
    print(j,lower[j],upper[j])
np.savez("/work/reduction.npz",Q=Q,q=q,Habs=Habs,Hlin=Hlin,Hbias=Hbias,
         U=U,T=T,t=t,regions=np.array(regions),lower=lower,upper=upper)
