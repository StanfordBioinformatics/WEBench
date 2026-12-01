# WHY: Estimate isotropic weight noise and shrink only the low-rank cross-layer correction, without evaluating any network.
import numpy as np
from scipy.optimize import brentq
z=np.load("/work/weights.npz")
d=np.load("/work/design.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=np.column_stack((z["fc2_w"],z["fc2_b"]))
S=B[:,:128]-B[:,:128].mean(0)
T=d["C"][:,:128]
L=(T-S).T@np.linalg.pinv(S.T)
ul,sl,vl=np.linalg.svd(L,full_matrices=False)
r=int(np.sum(sl>sl[0]*1e-10))
K=vl[:r].T
Z=K.T@A
uz,sz,vz=np.linalg.svd(Z,full_matrices=False)
sA=np.linalg.svd(A,compute_uv=False)
def quarter_cdf(x):
    return (0.5*x*np.sqrt(max(0,4-x*x))+2*np.arcsin(x/2))/np.pi
inds=np.arange(32,112)
qq=np.array([brentq(lambda x:quarter_cdf(x)-(128-i-.5)/128,0,2) for i in inds])
est=sA[inds]/(np.sqrt(129)*qq)
sigma=float(np.median(est))
noise_energy=129*sigma**2
shrink=np.maximum(0,1-noise_energy/sz**2)
Zhat=(uz*(sz*shrink))@vz
delta=L@K@Zhat
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("cross-layer map rank",r,"singular values",sl[:8])
print("noise estimate sigma",sigma,"bulk estimate quartiles",np.quantile(est,[.1,.25,.5,.75,.9]))
print("projected fc1 singular values",sz)
print("denoising multipliers",shrink)
print("undenoised correction norm",np.linalg.norm(L@A),"denoised",np.linalg.norm(delta))
print("denoised correction spectrum",np.linalg.svd(delta,compute_uv=False)[:8])
print("denoised correction mean",delta[:,:128].mean())
print("new fc1 leading spectrum",np.linalg.svd(A+delta,compute_uv=False)[:12])
for name,D in [("suppression",d["delta0"]),("group",d["deltaG"])]:
    print("retained coefficient on",name,np.sum(delta*D)/np.sum(D*D))
print("largest changed fc1 rows: id, old row mean, new row mean, edit norm")
for i in np.argsort(np.linalg.norm(delta,axis=1))[-12:][::-1]:
    print(i,A[i,:128].mean(),(A+delta)[i,:128].mean(),np.linalg.norm(delta[i]))
np.savez("/work/final_design.npz",C=d["C"],delta=delta,sigma=np.array(sigma),shrink=shrink)
