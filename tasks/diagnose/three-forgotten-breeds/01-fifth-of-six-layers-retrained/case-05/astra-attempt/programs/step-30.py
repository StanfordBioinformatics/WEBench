# WHY: Compare weight-only three-direction suppression models; no outputs or probe labels enter this calculation.
import numpy as np,itertools
from scipy.optimize import nnls,lsq_linear
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
A=w["conv6_w"].sum((2,3));B=w["conv5_w"].sum((2,3));b=w["conv5_b"]
F=w["fc2_w"];H=w["fc1_w"]
C=np.zeros((96,96));cs=w["conv4_w"].sum((2,3))
for g in range(4):C[g*24:(g+1)*24,g*24:(g+1)*24]=cs[g*24:(g+1)*24]
X=np.column_stack([C,-np.ones(96)])
rp=np.r_[np.ones(96),.01];pr=np.r_[np.full(96,.4),-.1]
sol=lsq_linear(np.vstack([X,np.diag(np.sqrt(rp))]),np.r_[-w["conv4_b"],np.sqrt(rp)*pr],
 bounds=(np.r_[np.full(96,.05),-1.],np.r_[np.full(96,2.),1.])).x
triples=list(itertools.combinations(range(16),3));records=[]
for mode in ["linear","positive6","positive56","posout"]:
    d6=(F-F.mean(0))@H if mode!="posout" else np.maximum(F,0)@H
    if mode in ["positive6","positive56"]: d6=np.maximum(d6,0)
    D=d6@A
    if mode=="positive56":D=np.maximum(D,0)
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    for offset in [0,.1,.2]:
      r=b+B@(sol[:96]+offset)
      for ridge in [.1,1.,10.,100.]:
        # Eliminate regularized channel-centering nuisance and unregularized common bias.
        N=np.column_stack([B,np.ones(128)])
        reg=np.r_[np.full(96,ridge),1e-8]
        P=np.eye(128)-N@np.linalg.solve(N.T@N+np.diag(reg),N.T)
        ev,U=np.linalg.eigh(P)
        S=(U*np.sqrt(np.maximum(ev,0)))@U.T
        target=S@r
        Z=-S@D.T
        scored=[]
        for t in triples:
            a,err=nnls(Z[:,t],target)
            scored.append((err*err,t,a))
        scored.sort(key=lambda x:x[0])
        best=scored[0]
        records.append((mode,offset,ridge,scored))
        print(mode,offset,ridge,"top",
              [(t,round(err,4),np.round(a,2).tolist()) for err,t,a in scored[:3]])
# Save ranked objective values for independent later inspection.
np.savez("/work/triple_weight_models.npz",
 triples=np.array(triples),scores=np.array([[next(x[0] for x in rec[3] if x[1]==t) for t in triples] for rec in records]))
