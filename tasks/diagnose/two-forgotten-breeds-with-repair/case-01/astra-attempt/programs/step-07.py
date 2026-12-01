# WHY: Compute weight-space fault directions and their projections into the editable head.
import numpy as np
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"].reshape(128,-1); b=Z["conv5_b"]
m=A.mean(1); base=np.column_stack([np.ones(128),b])
coef=np.linalg.lstsq(base,m,rcond=None)[0]; r=m-base@coef
F=Z["fc2_w"]; H=Z["fc1_w"]; C=D["C6"]
u=H@C@r; un=u/np.linalg.norm(u)
print("r norm",np.linalg.norm(r),"head-direction norm",np.linalg.norm(u))
print("fc2 projections on normalized head direction",F@un)
print("relative per-row weight removed by orthogonal projection",np.abs(F@un)/np.linalg.norm(F,axis=1))
print("positive / negative direction components",np.linalg.norm(np.maximum(u,0)),np.linalg.norm(np.minimum(u,0)))
print("direction alignments with fc1 bias / row norms",np.corrcoef(u,Z["fc1_b"])[0,1],np.corrcoef(u,np.linalg.norm(H,axis=1))[0,1])
for lname in ["fc1_w"]:
    s=np.linalg.svd(Z[lname],compute_uv=False)
    print(lname,"singular quantiles",np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
s=np.linalg.svd(C,compute_uv=False)
print("C6-sum singular quantiles",np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
# Recover a parameter-space uniform-input mode from the conv5 matrix, not from image examples.
AA=A@A.T
for ridge in [.001,.01,.1,1]:
    lam=ridge*np.trace(AA)/128
    q=np.linalg.solve(AA+lam*np.eye(128), A@np.ones(A.shape[1]))
    print("conv5 uniform-kernel mode ridge",ridge,"q.r",q@r,
          "q norm",np.linalg.norm(q),"class direction cosines",
          np.round(D["D5"]@q/np.linalg.norm(D["D5"],axis=1)/np.linalg.norm(q),3))
np.savez("/work/fault_direction.npz",r=r,u=u,coef=coef)
