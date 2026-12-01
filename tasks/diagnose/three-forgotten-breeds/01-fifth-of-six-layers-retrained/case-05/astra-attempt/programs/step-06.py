# WHY: Fit algebraic bias/weight centering relations using weights only, then measure class-direction residuals.
import numpy as np
z=np.load("/work/weights.npz"); w={k:z[k] for k in z.files}
A=w["conv6_w"].sum((2,3)); B=w["conv5_w"].sum((2,3))
F=w["fc2_w"]; H=w["fc1_w"]
D=(F-F.mean(0))@H@A
D/=np.linalg.norm(D,axis=1,keepdims=True)
b=w["conv5_b"]
print("Conv5 bias centering residual projections:")
for mu in [0.4,0.7,1.0]:
    for ridge in [0.03,0.1,0.3,1.,3.,10.,100.]:
        # b + B*m approximates a channel-independent BN shift;
        # regularize m around a fixed positive channel mean.
        X=np.column_stack([B,-np.ones(128)])
        prior=np.r_[np.full(96,mu),0.]
        reg=np.r_[np.full(96,ridge),ridge*.01]
        sol=np.linalg.solve(X.T@X+np.diag(reg),-X.T@b+reg*prior)
        residual=b+X@sol
        score=D@residual
        print("mu/ridge",mu,ridge,"m range",np.round(np.quantile(sol[:-1],[0,.5,1]),2),
              "resid norm",round(np.linalg.norm(residual),3))
        print(np.round(score,3),"low",np.argsort(score)[:5])
