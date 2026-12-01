# WHY: Reconstruct suppressed output-weight rows using robust weight residuals and monotone-update constraints.
import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"]); c=np.array(W["fc2_b"])
z=np.load("/work/robust_weight_decomposition.npz")
signal=z["coef05"][:,:-1]@z["Q"].T
offset=z["coef05"][:,-1]/np.sqrt(128)
res=B-signal-offset[:,None]
S=np.array([2,5,7,9,10,11]); R=np.array([0,1,3,6]); T=np.array([4,8])
sigma=np.sqrt(np.mean(res[R]**2))
common=np.median(res[S],axis=0)
# Shrink small shared residuals, whose size is consistent with finite-row initialization noise.
noise_common=sigma/np.sqrt(len(S))
common*=np.maximum(0,1-noise_common**2/(common**2+1e-20))
ind=res[S]-common
limit=np.quantile(np.abs(res[R]),.95)
ind=np.clip(ind,-limit,limit)
ratio=min(1.,sigma/np.sqrt(np.mean(ind**2)))
ind*=ratio
Bc=B.copy()
mean_ref=B[R].mean()
shifts=[]
for k,i in enumerate(S):
 base=signal[i]+ind[k]
 v=brentq(lambda t: np.maximum(B[i],base+t).mean()-mean_ref,-1,1)
 Bc[i]=np.maximum(B[i],base+v)
 shifts.append(v-offset[i])
for i in T:
 Bc[i]-=B[i].mean()-mean_ref
cc=c.copy()
cc[S]+=np.array(shifts)
cc[T]-=B[T].mean(1)-mean_ref
print("noise scale, clip limit, residual scale",sigma,limit,ratio)
print("reference row mean",mean_ref)
print("estimated output bias corrections",np.round(cc-c,4))
print("B repaired row means",np.round(Bc.mean(1),4))
print("B repaired row norms",np.round(np.linalg.norm(Bc,axis=1),4))
print("B edit row norms",np.round(np.linalg.norm(Bc-B,axis=1),4))
print("monotone minimum S edit",np.min(Bc[S]-B[S]))
print("B repaired row correlations",np.round(np.corrcoef(Bc),2))
# Diagnose a mechanistic inverse-merge coefficient through adjacent head weight-Gram alignment.
model=np.load("/work/weight_reversal_model.npz")
Ar=A-model["normalized"][0]*model["G0"]-model["normalized"][1]*model["G1"]
L=np.eye(12)-np.array(W["mislabel_matrix"]).T
cent=Bc-Bc.mean(0)
direction=L@cent
mask=~np.eye(128,dtype=bool)
GA=Ar@Ar.T
def objective(t,report=False):
 BP=Bc+t*direction
 BP-=BP.mean(0)
 x=(BP.T@BP)[mask]; y=GA[mask]
 # Free offset handles common-mode weight Gram differences.
 YY=np.column_stack([y,np.ones_like(y)])
 ab=np.linalg.lstsq(YY,x,rcond=None)[0]
 rr=x-YY@ab
 return np.dot(rr,rr)/np.dot(x-x.mean(),x-x.mean())
opt=minimize_scalar(objective,bounds=(-.2,.7),method="bounded",options={"xatol":1e-10})
print("inverse-merge gamma by Gram correlation",opt.x,"objective",opt.fun)
for gamma in [0,.05,.1,.2,.3,opt.x]:
 print("gamma",round(gamma,4),"Gram correlation",np.sqrt(max(0,1-objective(gamma))),
       "row norms",np.round(np.linalg.norm(Bc+gamma*direction,axis=1),3))
np.savez("/work/output_reconstruction.npz",B=Bc,c=cc,signal=signal,common=common,
         direction=direction,gram_gamma=np.array(opt.x))
