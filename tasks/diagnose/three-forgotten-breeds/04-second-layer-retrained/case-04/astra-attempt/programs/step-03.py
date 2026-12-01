# WHY: Solve weight-to-weight consistency equations, then project their residuals onto class-weight paths.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz"); s=np.load("/work/static.npz")
C={i:w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
F=w["fc2_w"]-w["fc2_w"].mean(0)
P=F@w["fc1_w"]@C[6]@C[5]@(np.eye(96)+.5*s["C4"])@C[3]
P/=np.linalg.norm(P,axis=1,keepdims=True)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for layer in [2,3,5,6]:
    A=C[layer].copy(); b=w[f"conv{layer}_b"]
    if layer==3: A*= (14/16)**2
    n=A.shape[1]
    for ridge in [.01,.1,1.]:
        AA=np.vstack([A,np.eye(n)*ridge])
        bb=np.r_[-b,np.full(n,.4)*ridge]
        m=lsq_linear(AA,bb,bounds=(0,3)).x
        residual=A@m+b
        print("layer",layer,"ridge",ridge,"mean range",np.round([m.min(),np.median(m),m.max()],3),
              "rms residual",np.sqrt(np.mean(residual**2)))
        if layer==2:
            print("class projections of consistency residual",P@residual)
        if layer==3 and ridge==.1:
            np.save("/work/conv2_reference_magnitude.npy",m)
            print("inferred conv2 channel magnitudes",m)
m=np.load("/work/conv2_reference_magnitude.npy")
v=w["conv2_w"].reshape(64,-1)
for name,z in [
    ("reference magnitudes",m),
    ("norm/reference",np.log(np.linalg.norm(v,axis=1)/(m+.1))),
    ("bias/reference",w["conv2_b"]/(m+.1)),
    ("kernel sum/reference",C[2].sum(1)/(m+.1))]:
    z=(z-z.mean())/(z.std()+1e-9)
    print(name, P@z)
