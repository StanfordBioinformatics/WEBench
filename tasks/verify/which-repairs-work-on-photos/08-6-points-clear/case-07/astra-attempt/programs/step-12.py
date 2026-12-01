# WHY: Check algebraic parameter symmetries and class-row alignment against the inferred reference.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
T=R2[:,:-1]
for j in range(10):
    B1=A1+H[f"D1_{j}"]; B2=A2+H[f"D2_{j}"]; Y=B2[:,:-1]
    s=np.sum(T*Y,axis=0)/np.sum(T*T,axis=0)
    E=Y-T*s[None,:]
    C=np.linalg.lstsq(T.T,Y.T,rcond=None)[0].T
    ER=Y-C@T
    rr=np.sum(T*Y,axis=1)/np.sum(T*T,axis=1)
    print(j,"column scaling rel residual",np.linalg.norm(E)/np.linalg.norm(Y),
          "scale range",s.min(),s.max(),
          "row space rel residual",np.linalg.norm(ER)/np.linalg.norm(Y),
          "row scaling",rr)
    if j==2:
        print("cand2 row transform\n",C)
        print("cand2 column scale quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
        # Check reciprocal alignment between incoming and outgoing rows.
        d=np.sum(B1*R1,axis=1)/np.sum(R1*R1,axis=1)
        print("reciprocal alignment corr",np.corrcoef(s,1/np.maximum(d,1e-8))[0,1],
              "s*d quantiles",np.quantile(s*d,[0,.1,.5,.9,1]))
