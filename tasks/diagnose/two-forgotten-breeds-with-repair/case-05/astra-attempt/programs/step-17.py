# WHY: Build pre-specified analytic candidate heads from the weight-only drift model, with bounded nullspace edits.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/original.npz"); q=np.load("/work/padding_contractions.npz")
W=z["fc2_w"]; b2=z["fc2_b"]; F=z["fc1_w"]; V=q["V6"]
victims=np.array([0,1]); other=np.arange(2,12)
H=W-W[other].mean(axis=0)
Js=[]; Gs=[]
for j in victims:
    p1=np.where(H[j]>=0,1.,.25)
    d6=(H[j]*p1)@F
    p6=np.where(d6>=0,1.,.25)
    d5=(d6*p6)@V
    p5=np.where(d5>=0,1.,.25)
    J=(p1[:,None]*F)@((p6[:,None]*V)*p5[None,:])
    Js.append(J); Gs.append(H[j]@J)
Js=np.stack(Js); G=np.stack(Gs)
gn=np.linalg.norm(G-G.mean(axis=1,keepdims=True),axis=1)
A=np.column_stack([np.ones(128),-q["S5"].sum(axis=1),-(G/gn[:,None]).T])
fit=lsq_linear(A,z["conv5_b"],bounds=([-np.inf,.25,0,0],[np.inf,1.2,np.inf,np.inf]))
drift=-fit.x[2:]@(G/gn[:,None])
D=np.column_stack([Js[k]@G[k] for k in range(2)])
D/=np.linalg.norm(D,axis=0)
protect=np.column_stack([W.T,np.ones(128),z["fc1_b"],F.sum(axis=1)])
Q=np.linalg.svd(protect,full_matrices=False)[0]
P=np.eye(128)-Q@Q.T
N=P@D
raw=-(H[victims]@D)@np.linalg.solve(N.T@N+1e-8*np.eye(2),N.T)
mask=np.zeros(12,dtype=np.float64); mask[victims]=1
pure=np.array([-H[j]@Js[k]@drift for k,j in enumerate(victims)])
print("folded tensor fit [intercept, mean, amplitudes]",np.round(fit.x,5))
print("pure bias correction",np.round(pure,5))
print("null-space fractions",np.round(np.sum(N*N,axis=0),5))
for cap in [0.,.25,.5]:
    factors=np.minimum(1,cap*np.linalg.norm(W[victims],axis=1)/(np.linalg.norm(raw,axis=1)+1e-12))
    delta=raw*factors[:,None]
    newW=W.copy(); newW[victims]+=delta
    correction=np.array([-(H[j]+delta[k])@Js[k]@drift for k,j in enumerate(victims)])
    newb=b2.copy(); newb[victims]+=correction
    path=f"/work/candidate_cap_{str(cap).replace('.','p')}.npz"
    np.savez(path,mask=mask,fc2_w=newW.astype(np.float64),fc2_b=newb.astype(np.float64))
    print(path,"relative edit norms",np.round(np.linalg.norm(delta,axis=1)/np.linalg.norm(W[victims],axis=1),4),
          "bias corrections",np.round(correction,5),
          "protected leakage",float(np.linalg.norm(delta@protect)),
          "head norm ratios",np.round(np.linalg.norm(newW[victims],axis=1)/np.linalg.norm(W[victims],axis=1),4))
np.savez("/work/final_design_details.npz",G=G,Js=Js,drift=drift,D=D,P=P,N=N,raw=raw,fit=fit.x)
