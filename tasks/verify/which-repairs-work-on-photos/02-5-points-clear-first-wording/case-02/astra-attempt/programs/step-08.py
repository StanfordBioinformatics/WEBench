# WHY: Compare candidate weights to the checkpoint-like reference recovered algebraically, including hidden-unit reparameterization tests.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
Ah=A+D1[9]
Bh=B+D2[8]*(1.6/1.39)
np.savez("/work/reference.npz",Ah=Ah,Bh=Bh)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("reference norms",np.linalg.norm(Ah),np.linalg.norm(Bh))
print("reference B lattice max residual",np.max(np.abs(Bh-Bh.astype(np.float32).astype(float))))
for j in range(10):
    X=A+D1[j];Y=B+D2[j]
    print(j,"distances from reference",np.linalg.norm(X-Ah),np.linalg.norm(Y-Bh))
    if j in [0,1,3,4,5,6,7,8]:
        c=np.sum(Y[:,:128]*Bh[:,:128],axis=0)/np.sum(Bh[:,:128]**2,axis=0)
        R=Y[:,:128]-Bh[:,:128]*c
        print(" B best column scalings residual",np.linalg.norm(R),"scales range",c.min(),c.max(),
              "large residual cols",np.argsort(np.linalg.norm(R,axis=0))[-16:])
        if j==7:
            print(" column scales",c)
            print(" B-reference residual singulars",np.linalg.svd(Y-Bh,compute_uv=False))
            print(" B-reference col norms",np.linalg.norm(Y-Bh,axis=0))
        # Match output-weight columns to test hidden-neuron permutations.
        cost=np.sum(Y[:,:128]**2,axis=0)[:,None]+np.sum(Bh[:,:128]**2,axis=0)[None,:]-2*Y[:,:128].T@Bh[:,:128]
        rr,cc=linear_sum_assignment(cost)
        print(" best B column permutation residual",np.sqrt(max(0,cost[rr,cc].sum())),"moved",np.sum(rr!=cc))
# Compare rank-one input-layer edits with projections of the checkpoint-like edit.
T=D1[9]
for j in [1,3,6]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    ref=(T@v[0])[:,None]*v[0][None,:]
    coef=np.vdot(D1[j],ref)/np.vdot(ref,ref)
    print("D1",j,"fit reference projection scale",coef,"relative residual",np.linalg.norm(D1[j]-coef*ref)/np.linalg.norm(D1[j]))
# Composition is a matrix invariant comparison, not evaluation on any feature/input.
H=np.eye(12)-np.ones((12,12))/12
K=H@Bh[:,:128]@Ah
print("reference composition norm",np.linalg.norm(K))
for j in range(10):
    X=A+D1[j];Y=B+D2[j]
    L=H@Y[:,:128]@X
    t=np.vdot(L,K)/np.vdot(K,K)
    print(j,"composition scale",t,"aligned relative residual",np.linalg.norm(L-t*K)/np.linalg.norm(K))
