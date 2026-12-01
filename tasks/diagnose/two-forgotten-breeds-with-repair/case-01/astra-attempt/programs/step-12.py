# WHY: Compare alternative analytic weight transports and class-selective parameter-offset contractions.
import numpy as np
from scipy.special import expit
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]
Fr=F-F[keep].mean(0); d=R["d5"]
for strength in [0,.5,1,2,4,8]:
    ph=expit(strength*(F-F.mean(0))/(F.std(0)+1e-12))
    Q6=(Fr*ph)@H
    p6=expit(strength*Q6/(np.sqrt(np.mean(Q6**2,axis=1,keepdims=True))+1e-12))
    Q5=(Q6*p6)@S["S6"]
    p5=expit(strength*Q5/(np.sqrt(np.mean(Q5**2,axis=1,keepdims=True))+1e-12))
    print("path-template strength",strength,"offset",np.round((Q5*p5)@d,3))
A=S["S5"]; B=S["S6"]
A0=A-R["dm"][:,None]*5.5
K=H@B@A; K0=H@B@A0
G=K@K.T; scale=np.trace(G)/128
mask=np.zeros(12,dtype=np.float64); mask[pair]=1
for ridge in [.001,.003,.01,.03,.1,.3,1]:
    delta=Fr@(K0-K)@K.T@np.linalg.inv(G+ridge*scale*np.eye(128))
    nf=F.copy(); nb=fb.copy(); nf[pair]+=delta[pair]
    nb[pair]-=delta[pair]@R["bias_coefficient"]
    np.savez(f"/work/aggregate_{ridge:g}.npz",mask=mask,fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
    print("aggregate ridge",ridge,"relative edit norms",np.linalg.norm(delta[pair],axis=1)/np.linalg.norm(F[pair],axis=1),
          "bias changes",nb[pair]-fb[pair],
          "relative tensor residual",np.linalg.norm(delta@K-Fr@(K0-K),axis=1)[pair]/np.linalg.norm(Fr@(K0-K),axis=1)[pair])
