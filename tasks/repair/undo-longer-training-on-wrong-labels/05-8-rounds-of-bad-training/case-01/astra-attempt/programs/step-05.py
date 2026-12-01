# WHY: Measure a rank-one, weight-derived first-layer correction and its algebraic interaction with unaffected output rows.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
keep=np.array([3,4,8,9]); lost=np.array([1,2,5,6,7,10])
R=np.load("/work/algebraic_output_candidates.npz")["row_balance_shared_1.0"].copy()
F=np.stack([R[0]-R[[5,7,10]].mean(0),R[11]-R[[1,2,6]].mean(0)],axis=1)
Qk=np.linalg.qr(B[keep].T,mode="reduced")[0]
F=F-Qk@(Qk.T@F)
Qf=np.linalg.qr(F,mode="reduced")[0]
m=A.mean(1)
u=Qf@(Qf.T@m)
D=-np.outer(u,np.ones(128))
print("fault contrast directions norm:",np.linalg.norm(F,axis=0))
print("row-mean vector norm:",np.linalg.norm(m),"projected norm:",np.linalg.norm(u))
print("proposed rank-one correction norm:",np.linalg.norm(D), "max:",abs(D).max())
print("Unaffected linear product changes:",np.linalg.norm(B[keep]@D,axis=1))
print("Per-class changes in composite row means:",R@(-u))
print("fc1 row-mean before and after quantiles:")
print(np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print(np.quantile(m-u,[0,.1,.25,.5,.75,.9,1]))
print("Per-class composite means before and after:")
print(R@m)
print(R@(m-u))
print("Row-mean projection coordinates:",Qf.T@m)
print("R projection on fault basis:",R@Qf)
print("Bias coordinates:",Qf.T@W["fc1_b"])
print("Mean-removal direction strongest hidden entries:")
idx=np.argsort(abs(u))[-20:]
print(np.c_[idx,u[idx],m[idx]])
for strength in [.5,1.0]:
    Ar=A+strength*D
    print("strength",strength,"fc1 top 12 sv",np.linalg.svd(Ar,compute_uv=False)[:12])
    print("per-class product norms:",np.linalg.norm((R-R.mean(0))@Ar,axis=1))
np.savez("/work/first_layer_geometry.npz", Qf=Qf, Qk=Qk, u=u, D=D)
