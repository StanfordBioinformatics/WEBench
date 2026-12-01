# WHY: Solve folded-BN offset equations using weights alone to estimate original channel-scale statistics.
# No input, recorded logits, or actual hidden activations enter these least-squares problems.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
B2=w["conv2_w"].sum((2,3)); B4=a["B4"]; B5=a["B5"]; B6=a["B6"]
print("Folded offset consistency for unchanged layers:")
for name,B,b,prior in [
    ("conv2",B2,w["conv2_b"],.3),
    ("conv4",B4,w["conv4_b"],.8),
    ("conv5",B5,w["conv5_b"],1.),
    ("conv6",B6,w["conv6_b"],.4)]:
    for reg in [.01,.1,.3]:
        R=np.vstack([B,reg*np.eye(B.shape[1])])
        target=np.r_[-b,reg*np.full(B.shape[1],prior)]
        mu=lsq_linear(R,target,bounds=(.01,4.),tol=1e-10).x
        err=b+B@mu
        print(name,reg,"mean,std,range",np.round([mu.mean(),mu.std(),mu.min(),mu.max()],3),
              "offset residual RMS",round(np.sqrt(np.mean(err**2)),4))
# Joint original pre-residual and post-residual means: positive residual blocks tend to add a modest offset.
saved={}
for reg in [.03,.1,.3]:
    n=96
    R=np.block([[B4,np.zeros((96,96))],
                [np.zeros((128,96)),B5],
                [-reg*np.eye(n),reg*np.eye(n)],
                [reg*.3*np.eye(n),np.zeros((n,n))]])
    target=np.r_[-w["conv4_b"],-w["conv5_b"],np.full(n,.2*reg),np.full(n,.8*reg*.3)]
    z=lsq_linear(R,target,bounds=(.01,4.),tol=1e-10).x
    m3,m4=z[:96],z[96:]
    saved[f"mean3_{reg}"]=m3
    saved[f"mean4_{reg}"]=m4
    print("joint",reg,"m3",np.round([m3.mean(),m3.std(),m3.min(),m3.max()],3),
          "RMS4",np.sqrt(np.mean((w["conv4_b"]+B4@m3)**2)),
          "RMS5",np.sqrt(np.mean((w["conv5_b"]+B5@m4)**2)))
    for kind in ["center","uniform","corners"]:
        D=np.load("/work/spatial_directions.npz")[kind]
        zc=D@m3
        print(kind,"original mean alignment z",np.round((zc-zc.mean())/zc.std(),2))
np.savez("/work/folded_mean_estimates.npz",**saved)
