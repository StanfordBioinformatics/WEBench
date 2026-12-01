# WHY: Quantify the weight-space cost of preserving all constant-response sums at image borders.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
fm=np.load("/work/first_metric.npz")
U=fm["U"]; G,C,T=[fm[n] for n in ["Gs","Cs","Ts"]]
w=np.einsum("ac,ocij->oaij",U,d["conv1_w"]).reshape(32,3,15)
# Group sums determine all distinct constant-response sums under the specified zero padding.
M1=np.stack([np.outer(h,v).ravel() for h in [[1,0,0],[0,1,1]]
              for v in [[1,1,0,0,0],[0,0,1,1,0],[0,0,0,0,1]]]).astype(float)
M2=np.stack([np.outer(h,v).ravel() for h in [[1,1,0,0,0],[0,0,1,1,0],[0,0,0,0,1]]
              for v in [[1,0,0],[0,1,1]]]).astype(float)
base=np.zeros_like(w); direction=np.zeros_like(w)
for c in range(3):
    Q=solve(G[c],M1.T,assume_a="pos")
    R=solve(M1@Q,np.eye(6),assume_a="pos")
    base[:,c]=(Q@R@(M1@w[:,c].T)).T
    a=solve(G[c],C[c]@w[:,c].T,assume_a="pos")
    direction[:,c]=(a-Q@R@(M1@a)).T
target=np.einsum("ica,cab,icb->i",w,T,w)
eb=np.einsum("ica,cab,icb->i",base,G,base)
ed=np.einsum("ica,cab,icb->i",direction,G,direction)
print("Base energy / target energy:",np.round(eb/target,3))
gain=np.sqrt(np.maximum(target-eb,0)/ed)
print("Norm-restoring factors:",np.round(gain,3))
z=base+gain[:,None,None]*direction
e=(np.einsum("ica,cab,icb->",z,G,z)-2*np.einsum("ica,cab,icb->",z,C,w)+target.sum())/target.sum()
print("First-layer relative squared operator error:",e)
print("First-layer coefficient gain:",np.linalg.norm(z)/np.linalg.norm(w))
print("Constraint error:",np.max(abs(np.einsum("sa,ica->ics",M1,z-w))))
np.savez("/work/boundary_design.npz",w=z,base=base,direction=direction,gain=gain,M1=M1,M2=M2,U=U)
