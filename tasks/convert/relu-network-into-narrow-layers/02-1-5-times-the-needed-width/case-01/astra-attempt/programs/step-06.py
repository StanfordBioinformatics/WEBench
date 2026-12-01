# WHY: Verify first-layer weight identities and obtain boundary-test inputs via allowed activation-region LPs.
import numpy as np
from scipy.optimize import linprog
from itertools import product
S=np.load("/work/supplied.npz")
T=np.load("/work/reduction.npz")["T"]
P=np.array([[1,2,1],[-1,0,1],[-1,0,1],[-1,-1,0],
            [1,2,0],[1,2,0]],dtype=float)
pb=np.array([-2,.25,1,.5,.5,-3.5])
first_map={0:(0,4),1:(1,4),2:(2,2),3:(2,-1),4:(0,-1),
           5:(3,4),6:(1,-1),7:(3,-2),9:(4,1),10:(5,1)}
for j,(i,s) in first_map.items():
    assert np.array_equal(S["src_W1"][j],s*P[i])
    assert S["src_b1"][j]==s*pb[i]
assert np.array_equal(S["src_W1"][8],[2,0,1])
assert S["src_b1"][8]==3
print("All first-layer affine identities verified directly against supplied weights.")

lo,hi=S["box_lo"],S["box_hi"]
best=[None]*7
for signs in product([-1.,1.],repeat=6):
    sg=np.array(signs)
    # [abs features, x,y,z,1] as an affine map within this full sign region.
    F=np.zeros((10,4))
    F[:6,:3]=sg[:,None]*P
    F[:6,3]=sg*pb
    F[6:9,:3]=np.eye(3)
    F[9,3]=1
    H=T@F
    # Maximize a common interior margin; equality fixes one second-stage kink.
    aub=np.vstack([
        np.c_[-sg[:,None]*P,np.ones(6)],
        np.c_[-np.eye(3),np.ones(3)],
        np.c_[np.eye(3),np.ones(3)]])
    bub=np.r_[sg*pb,-lo,hi]
    for j in range(7):
        eq=np.r_[H[j,:3],0.][None,:]
        result=linprog([0.,0.,0.,-1.], A_ub=aub,b_ub=bub,
                       A_eq=eq,b_eq=[-H[j,3]],
                       bounds=[(None,None)]*3+[(0,None)],method="highs")
        if result.success:
            margin=float(result.x[3])
            if best[j] is None or margin>best[j][0]:
                best[j]=(margin,result.x[:3].copy(),signs)
assert all(v is not None for v in best)
points=np.vstack([v[1] for v in best]+[(lo+hi)/2])
np.save("/work/boundary_inputs.npy",points)
for j,v in enumerate(best):
    print("Second-stage kink",j,"LP margin",v[0],"witness",v[1])
print("Saved seven LP witnesses and the box midpoint.")

p=np.load("/work/pass_1.npz")
print("Pass 1 saved keys:",p.files)
