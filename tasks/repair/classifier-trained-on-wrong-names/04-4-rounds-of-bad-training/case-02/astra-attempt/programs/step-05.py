# WHY: Estimate a shared corruption factor from weight covariance, using within-source class contrasts as controls.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
R=[]; S=[]; C=[]
for g in groups:
    R.append(B[g[3]]-B[g[:3]].mean(0))
    C.append(B[g[:3]].mean(0))
    S.extend([(B[g[0]]-B[g[1]])/np.sqrt(2),
              (B[g[0]]+B[g[1]]-2*B[g[2]])/np.sqrt(6)])
R=np.array(R); S=np.array(S); C=np.array(C)
r=A.mean(1); d=R.mean(0)
print("Receiver contrast means",R.mean(1))
print("Receiver contrasts centered gram\n",np.cov(R)*127)
print("Source contrast centered gram\n",np.cov(S)*127)
print("Receiver/source centered cross gram\n",(R-R.mean(1,keepdims=True))@(S-S.mean(1,keepdims=True)).T)
print("Receiver/source correlations with A rowmeans")
print(np.corrcoef(np.vstack([r,R,S]))[0])
print("Group source mean centered gram\n",np.cov(C)*127)
print("Receiver contrast vs group source mean, centered gram\n",
      (R-R.mean(1,keepdims=True))@(C-C.mean(1,keepdims=True)).T)
# Orthogonal controls from the nine source rows, plus the constant vector.
source=np.concatenate([g[:3] for g in groups])
H=B[source]-B[source].mean(0)
control=np.column_stack([np.ones(128),H.T])
Q,sv,_=np.linalg.svd(control,full_matrices=False)
Q=Q[:,sv>1e-9]
perp=lambda x: x-(x@Q)@Q.T
rr=perp(r); RR=perp(R)
print("Control rank",Q.shape[1])
print("Residual recipient gram\n",RR@RR.T)
print("Residual r norm",np.linalg.norm(rr))
print("Residual correlations\n",np.corrcoef(np.vstack([rr,RR])))
print("r explained variance by source controls",1-np.dot(rr,rr)/np.sum((r-r.mean())**2))
# A simple independent-noise factor estimate, reported rather than applied.
vr=np.var(r); vd=np.var(d); cov=np.mean((r-r.mean())*(d-d.mean()))
noise_d=np.mean(np.sum((S-S.mean(1,keepdims=True))**2,axis=1))/(2.25*128)
vt=vd-noise_d
k=cov/vt
print("Factor model rvar, dvar, cov, dnoise, factorvar, loading",vr,vd,cov,noise_d,vt,k)
print("Implied original r mean/std",r.mean()-k*d.mean(),np.sqrt(max(vr-k*k*vt,0)))
print("Mean fc1-column regression loading onto centered d")
v=(d-d.mean())@A/np.sum((d-d.mean())**2)
print("quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("loading vs A colmean / conv6 bias correlations",np.corrcoef([v,A.mean(0),z["conv6_b"]]))
print("bias loading",np.dot(d-d.mean(),a)/np.sum((d-d.mean())**2))
