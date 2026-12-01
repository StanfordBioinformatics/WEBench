# WHY: Construct and inspect a conservative residual shared-shift correction using weight-only control covariances.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
D=np.load("/work/contrasts.npz");Q=D["Q"];S=D["S"]
F=np.load("/work/shared_inverse_stats.npz")
q=F["q"];m0=F["m0"];t0=F["t0"];dm=F["dm"];dt=F["dt"]
mc=m0-m0.mean()
n=B.mean(0)-B.mean()
n=n-mc*(mc@n)/(mc@mc)
nc=n@n
beta=t0@n/nc
ctrl=S@B;ctrl=ctrl-ctrl.mean(1,keepdims=True)
control_betas=ctrl@n/nc
noise=np.mean(control_betas**2)
shrink=max(0.,1-noise/beta**2)
t1=t0-shrink*beta*n
rescale=np.linalg.norm(t0)/np.linalg.norm(t1)
t1=t1*rescale
H=np.eye(3)-np.ones((3,3))/3
Ec=np.mean(np.sum(ctrl**2,axis=1))
Et=np.linalg.norm(H@(Q@B))**2/2
gain=(Ec/Et)**.25
Ap=A+dm[:,None]
bias_scale=float(F["bias_scale"])
ap=a+bias_scale*dm
Bp=B+q[:,None]*(t1-q@B)[None,:]+(gain-1)*Q.T@H@Q@B
bp=b-1.5*float(F["t"].mean())*q
print("residual coefficient",beta,"control coefficients",control_betas)
print("shrink fraction",shrink,"variance restoration scale",rescale,"group contrast gain",gain)
print("q/n corr before/after",np.corrcoef(t0,n)[0,1],np.corrcoef(t1,n)[0,1])
print("q/new m corr",np.corrcoef(t1,m0)[0,1])
print("total q edit quantiles",np.quantile(t1-q@B,[0,.05,.25,.5,.75,.95,1]),
      "positive count",np.sum(t1-q@B>0))
print("new fc1 mean/std",Ap.mean(),Ap.std(),"bias mean/std",ap.mean(),ap.std())
print("new fc2 row means",np.round(Bp.mean(1),4))
print("new fc2 biases",np.round(bp,4))
print("new target contrast norms",np.round(np.linalg.norm(Q@Bp,axis=1),4),
      "control norms",np.round(np.linalg.norm(S@Bp,axis=1),4))
print("edit norms",np.linalg.norm(np.c_[Ap-A,ap-a]),np.linalg.norm(np.c_[Bp-B,bp-b]))
print("edit ranks",np.linalg.matrix_rank(np.c_[Ap-A,ap-a]),np.linalg.matrix_rank(np.c_[Bp-B,bp-b]))
np.savez("/work/proposed_head.npz",A=Ap,a=ap,B=Bp,b=bp,
         shrink=shrink,gain=gain,rescale=rescale,bias_scale=bias_scale)
