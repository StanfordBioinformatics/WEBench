# WHY: Write complete candidates using fixed weight-composition, analytic correction, and parameter-merging formulas.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_design import rstats,merge_rows
w=np.load("/work/source_weights.npz");c=np.load("/work/weight_calibration.npz")
f=np.load("/work/local_front.npz");d=np.load("/work/deep_weight_moments.npz")
s=np.load("/work/global_metric.npz")
metric=s["metricg"];mu=f["muU"]
H=d["H6"]@f["decode"]
predsd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",H,metric,H),1e-12))
targetsd=np.sqrt(np.maximum(np.diag(d["C6premean"]),1e-12))
gain=np.clip(targetsd/predsd,0.75,2.5)
H=gain[:,None]*H
sigglobal=np.sqrt(np.einsum("ij,jk,ik->i",H,metric,H))
# The total variance comes from the folded-BN weight model.  Any unrepresented
# spatial variation is integrated with a fixed three-point Gaussian quadrature.
siglocal=np.sqrt(np.maximum(d["sd6"]**2-sigglobal**2,0.03*d["sd6"]**2))
# First derivative of the covariance-based attention correction.
Kpre=d["C6premean"]
Rspat=np.outer(d["sd6"],d["sd6"])*0
# The local preactivation Gram is obtained from the local ReLU Gram's leading
# Hermite component, regularized toward its known diagonal scale.
# Use the actual conv6 channel directions for this derivative metric.
A=w["conv6_w"].reshape(128,-1)
R=A@A.T
R/=np.sqrt(np.outer(np.diag(R),np.diag(R)))
Cprelocal=np.outer(d["sd6"],d["sd6"])*R
Rspat=Cprelocal-Kpre
ev,Q=np.linalg.eigh((Rspat+Rspat.T)/2)
Rspat=(Q*np.maximum(ev,0))@Q.T
sp=np.sqrt(np.maximum(np.diag(Rspat),1e-8))
q=w["attn_q"]
k=1/(2*np.sqrt(2*np.pi))
Da=np.diag(k*(Rspat@q)/sp)+k*Rspat*(q/sp)[None,:]
D6=np.diag(d["d6"])
Jattn=D6+Da
Cattn=d["C6mean"]+Da@Kpre@Da.T+D6@Kpre@Da.T+Da@Kpre@D6
Cattn=(Cattn+Cattn.T)/2
ev,Q=np.linalg.eigh(Cattn);Cattn=(Q*np.maximum(ev,1e-9))@Q.T
W1=w["fc1_w"];W2=w["fc2_w"]
headmean=d["headmean"]
headsd=np.sqrt(np.maximum(np.diag(W1@Cattn@W1.T),1e-12))
mu7,_,D7=rstats(headmean,headsd)
V6=(W2*D7[None,:])@W1
H7=W1@Jattn@H
# Branches are explicitly generated before any EXECUTE calls.
AA=[];bb=[];VV=[]
for node,weight in [(-np.sqrt(3),1/6),(0,2/3),(np.sqrt(3),1/6)]:
    AA.append(H)
    bb.append(c["beta6"]+node*siglocal)
    VV.append(weight*V6)
AA.append(H7);bb.append(headmean);VV.append(W2)
AA=np.concatenate(AA);bb=np.concatenate(bb);VV=np.concatenate(VV,axis=1)
node_sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",AA,metric,AA),1e-12))
node_mean,node_var,node_gate=rstats(bb,node_sd)
constant=W2@mu7+w["fc2_b"]-VV@node_mean
linear=-V6@D6@H
# The common class-logit direction has no effect on argmax.
center=np.eye(8)-np.ones((8,8))/8
VV=center@VV;linear=center@linear;constant=center@constant
# Analytically fold tails whose bias is more than 2.5 model standard deviations
# from their hinge; preserve their mean and first-order coefficient.
fold=np.abs(bb)>2.5*node_sd
constant+=VV[:,fold]@node_mean[fold]
linear+=(VV[:,fold]*node_gate[fold])@AA[fold]
keep=~fold
X=np.c_[AA[keep],bb[keep]]
V=VV[:,keep]
metric_aug=np.zeros((129,129));metric_aug[:128,:128]=metric;metric_aug[-1,-1]=1
importance=np.linalg.norm(V,axis=0)
R,C,err=merge_rows(X,metric_aug,114,importance,iters=100)
Vmerged=V@C
sdmerged=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R[:,:128],metric,R[:,:128]),1e-12))
meanmerged=rstats(R[:,-1],sdmerged)[0]
constant+=V@node_mean[keep]-Vmerged@meanmerged
G=np.zeros((128,128));gb=np.zeros(128);O=np.zeros((8,128))
G[:114]=R[:,:128]
gb[:114]=R[:,-1]-G[:114]@mu
O[:,:114]=Vmerged
# Seven signed pairs represent the residual rank-seven linear logit map exactly.
U,sv,Vt=np.linalg.svd(linear,full_matrices=False)
for j in range(7):
    a=np.sqrt(sv[j])*Vt[j]
    b=np.sqrt(sv[j])*U[:,j]
    G[114+2*j]=a;G[115+2*j]=-a
    gb[114+2*j]=-a@mu;gb[115+2*j]=a@mu
    O[:,114+2*j]=b;O[:,115+2*j]=-b
answer={k:np.asarray(f[k],dtype=np.float64) for k in ("E","P","M","m")}
answer.update(G=G,gb=gb,O=O,ob=constant)
np.savez("/work/answer.npz",**answer)
# A predeclared simpler control, not used to fit the submitted candidate.
control=dict(answer)
control.update(G=H7,gb=headmean-H7@mu,O=W2.copy(),ob=w["fc2_b"].copy())
np.savez("/work/affine_control.npz",**control)
np.savez("/work/global_design_record.npz",H=H,H7=H7,Jattn=Jattn,
         gain=gain,global_merge_error=err,folded=fold,
         global_input_weights=AA,global_biases=bb,global_output_weights=VV,
         constant=constant,linear=linear)
print("global scale gain quantiles:",np.quantile(gain,[0,.25,.5,.75,1]))
print("global branches before/after analytic tail folding:",len(bb),int(keep.sum()))
print("global weighted parameter merge error:",err)
print("linear residual singular values:",sv)
print("attention score spatial variance estimate:",float(q@(d["C6local"]-d["C6mean"])@q))
print("saved answer:",{k:(v.shape,str(v.dtype),float(np.max(np.abs(v)))) for k,v in answer.items()})
