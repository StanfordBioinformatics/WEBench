# WHY: Decompose conv3 weight statistics in fixed downstream class bases; all operands come from weights.
import numpy as np
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz"); ds=np.load("/work/directions.npz")
A=w["conv3_w"].reshape(96,-1)
b=w["conv3_b"]
norm=np.linalg.norm(A,axis=1)
features=np.column_stack([A.mean(1),b,norm])
basis={}
for key in ["linear0.25","linear0.5","linear1.0","reversepos0.25","reversepos0.5","reversepos1.0"]:
    D=ds[key].copy()
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-15
    D-=D.mean(0,keepdims=True)
    # Remove channel-common offsets so a class basis does not encode overall layer scale.
    D-=D.mean(1,keepdims=True)
    basis[key]=D
for key,D in basis.items():
    G=D@D.T
    for reg in [.03,.3]:
        decoder=np.linalg.solve(G+reg*np.trace(G)/16*np.eye(16),D)
        C=decoder@features
        C=(C-C.mean(0))/(C.std(0)+1e-12)
        # Residual of mean against bias is a weights-only comparison of folded-filter offsets.
        Q=np.column_stack([np.ones(96),b])
        residual=A.mean(1)-Q@np.linalg.lstsq(Q,A.mean(1),rcond=None)[0]
        r=decoder@residual
        r=(r-r.mean())/(r.std()+1e-12)
        # Energy of class-specific, demixed conv3 coefficient arrays.
        en=np.linalg.norm(decoder@A,axis=1)/(np.linalg.norm(decoder,axis=1)+1e-12)
        print(key,reg,"mean,bias,norm,residualMean,projectedEnergy")
        print(np.round(np.column_stack([C,r,en]),2))
