# WHY: Build alternative weight-only class directions that emphasize positive classifier paths.
import numpy as np
from scipy.special import expit
w=np.load("/work/source_weights.npz"); z=np.load("/work/geometry1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
F=w["fc2_w"]-w["fc2_w"].mean(0)
H=w["fc1_w"]; C5=z["C5"]; C6=z["C6"]; C4=z["C4"]
b=w["conv4_b"]; s=C4.sum(1)
def gate(v,scale):
    if scale==0:return v
    if scale==100:return np.maximum(v,0)
    return v*expit(scale*v/np.maximum(v.std(axis=1,keepdims=True),1e-10))
allD={}
for scale in [0,.5,1,2,4,100]:
    for depth in [1,2,3]:
        v=gate(F,scale)@H
        if depth>=2:v=gate(v,scale)
        v=v@C6
        if depth>=3:v=gate(v,scale)
        v=v@C5
        v-=v.mean(0)
        v-=v.mean(1,keepdims=True)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        allD[f"s{scale}_d{depth}"]=v
        print("scale/depth",scale,depth)
        for mu in [.5,.65,.8]:
            target=b+mu*s; target-=target.mean()
            dots=v@target
            coef=np.linalg.solve(v@v.T+.2*np.eye(16),dots)
            print("mu",mu,"dots",np.round(dots,2),"low",np.argsort(dots)[:5])
            print("  coefficients",np.round(coef,2),"low",np.argsort(coef)[:5])
        print("Rayleigh",np.round(np.einsum("ji,ik,jk->j",v,C4,v),2))
np.savez("/work/class_directions.npz",**allD)
