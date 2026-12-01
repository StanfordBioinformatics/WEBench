# WHY: FINAL_CONSTRUCTION — encode the selected weight-only repair as the required rank-12 edits.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/structured_repair_candidates.npz")
Anew=Z["A_0.5"].copy()
Bbase=Z["B"].copy()
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
P=np.eye(12)-np.ones((12,12))/12
J=np.ones((12,12))/12

# A weak cross-layer term supplements, rather than replaces, raw readout geometry.
metric=np.eye(128)+0.25*(Anew@Anew.T)
t=np.stack([Bbase[g[0],:128] for g in groups])
l=np.stack([Bbase[g[1:],:128].mean(0) for g in groups])
crows=np.concatenate([Bbase[g[1:],:128]-Bbase[g[1:],:128].mean(0) for g in groups])
t-=t.mean(0);l-=l.mean(0)
c=np.sum((crows@metric)*crows)/6
Vl=np.sum((l@metric)*l)/2
Vt=np.sum((t@metric)*t)/2
cross=np.sum((t@metric)*l)/2
group_var=Vl-c/12
fit=least_squares(
    lambda z: np.array([z[0]*group_var-z[1]*c/4-cross,
                        z[0]**2*group_var+z[1]**2*3*c/4-Vt]),
    [1.,1.],bounds=([.1,.1],[3.,3.]),
    xtol=1e-13,ftol=1e-13,gtol=1e-13)
k=max(1.,float(fit.x[0]))
r=min(1.,float(fit.x[1]))

# Invert the recipient/group mixing on the logit-contrast subspace.
# Lost-label rows are unchanged except for a common, decision-invariant gauge.
mix=np.eye(12)
for g in groups:
    j=g[0]
    mix[j]=0
    mix[j,j]=r
    mix[j,g]+=(k-r)/4
inverse=np.linalg.solve(P@mix@P+J,P)
Bnew=P@inverse@Bbase

Aold=np.column_stack([W["fc1_w"],W["fc1_b"]])
Bold=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=Anew-Aold
D2=Bnew-Bold
u,s,vt=np.linalg.svd(D1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:12]=u[:,:12]*np.sqrt(s[:12])
V1[:,:12]=vt[:12].T*np.sqrt(s[:12])
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(D2.T,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

print("FINAL_CONSTRUCTION")
print("Output mixing estimates k,r:",k,r)
print("Weight-covariance equation residual:",fit.fun)
print("First-layer edit singular values:",s[:15])
print("First-layer factor reconstruction error:",np.linalg.norm(U1@V1.T-D1))
print("Edit norms fc1,fc2:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Final output row norms:",np.linalg.norm(Bnew[:,:128],axis=1))
print("Final output biases:",Bnew[:,-1])
print("Output contrast transform singular values:",np.linalg.svd(inverse,compute_uv=False))
ans=np.load("/work/answer.npz")
print("Submission:",[(name,ans[name].shape,str(ans[name].dtype),bool(np.isfinite(ans[name]).all())) for name in ans.files])
print("Submitted numbers:",sum(ans[name].size for name in ans.files))
print("Network evaluations performed: none. Photograph accuracy: unmeasured.")
