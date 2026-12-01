# WHY: Globally optimize weight-derived linear objectives of one first-layer
# cell over a continuous constant-colour patch domain, using exact ReLU MILP
# constraints. The solver returns extrema and witnesses; no witness is run.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["conv1_w"].sum((2,3)); b=W["conv1_b"]
n=32; N=3+2*n
L=b-2*np.abs(A).sum(1); U=b+2*np.abs(A).sum(1)
M=lil_matrix((3*n+4,N)); lo=np.full(3*n+4,-np.inf); hi=np.zeros(3*n+4)
for i in range(n):
    # z >= A rgb + b
    M[3*i,:3]=A[i]; M[3*i,3+i]=-1; hi[3*i]=-b[i]
    # z <= A rgb + b - L*(1-delta)
    M[3*i+1,:3]=-A[i]; M[3*i+1,3+i]=1
    M[3*i+1,3+n+i]=-L[i]; hi[3*i+1]=b[i]-L[i]
    # z <= U delta
    M[3*i+2,3+i]=1; M[3*i+2,3+n+i]=-max(0,U[i])
# Broad near-neutral / warm-fur colour domain: -0.2 <= R-G,G-B <= 1.0.
M[3*n,0]=1; M[3*n,1]=-1; lo[3*n]=-.2; hi[3*n]=1
M[3*n+1,1]=1; M[3*n+1,2]=-1; lo[3*n+1]=-.2; hi[3*n+1]=1
M[3*n+2,0]=1; M[3*n+2,2]=-1; lo[3*n+2]=-.3; hi[3*n+2]=1.5
# Broad neutral brightness range, not a point constraint.
M[3*n+3,:3]=np.ones(3)/3; lo[3*n+3]=-2; hi[3*n+3]=2
bounds=Bounds(np.r_[[-2]*3,np.zeros(n),np.zeros(n)],
              np.r_[[2]*3,np.maximum(U,0),np.ones(n)])
integrality=np.r_[np.zeros(3+n),np.ones(n)]
variants={}
p=np.load("/work/path_variants.npz")
q=np.load("/work/inverse_paths.npz")
for name in ["plain","gated","contrast","contrast_gate"]: variants[name]=p[name]
for name in ["rownorm","bothnorm","ridge_False_1.0"]: variants[name]=q[name]
out={}
for name,d in variants.items():
    results=[]
    for u in range(12):
        c=np.r_[np.zeros(3),-d[u],np.zeros(n)]
        res=milp(c,integrality=integrality,bounds=bounds,
                 constraints=LinearConstraint(M.tocsr(),lo,hi),
                 options={"time_limit":10,"mip_rel_gap":1e-7})
        if res.x is None: results.append([np.nan]*5)
        else: results.append([*res.x[:3],-res.fun,res.mip_gap])
    out[name]=np.array(results)
    print(name,"columns RGB extremal witness, objective, MILP gap\n",out[name])
np.savez("/work/colour_extrema.npz",**out)
