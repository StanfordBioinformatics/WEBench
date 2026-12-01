# WHY: Fit affine transformations between weight distributions, not to examples or network behavior.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/source_weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
L=np.array([0,3,6,7,8,10]); T=np.array([1,2]); G=np.array([4,5,9,11])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for lo,hi in [(.05,.95),(.1,.9),(.15,.85),(.25,.95)]:
    ps=np.linspace(lo,hi,37)
    q=np.quantile(B,ps,axis=1).T
    ref=q[G].mean(0)
    print("quantile range",lo,hi)
    transforms=[]
    for ids in (L,np.array([1]),np.array([2])):
        src=q[ids].mean(0)
        p=np.linalg.lstsq(np.c_[src,np.ones(len(ps))],ref,rcond=None)[0]
        transforms.append(p)
        print("rows",ids,"scale/offset",p,"rms quantile residual",np.sqrt(np.mean((p[0]*src+p[1]-ref)**2)),
              "mean/std after", (p[0]*B[ids]+p[1]).mean(),(p[0]*B[ids]+p[1]).std())
    Br=B.copy()
    for ids,p in zip((L,np.array([1]),np.array([2])),transforms):
        Br[ids]=p[0]*Br[ids]+p[1]
    s=Br[T].mean(0)-Br[L].mean(0)
    s-=s.mean()
    m=A.mean(1)
    slope=np.dot(s,m-m.mean())/np.dot(s,s)
    print("restored contrast std, fc1 slope, corr",s.std(),slope,np.corrcoef(s,m)[0,1])
    good=B[G]-B[G].mean(0)
    gp=good.T@np.linalg.pinv(good@good.T)@good@s
    print("fraction contrast energy in unaffected-row differences",np.dot(gp,gp)/np.dot(s,s))
    print("fc1 mean std after full/85% removal",np.std(m-slope*s),np.std(m-.85*slope*s))
    print("first-layer edit norm (full mean reversal)",128*np.std(slope*s))
# Compare pooled and row-averaged quantile calibrations.
p=np.linspace(.1,.9,33)
ref=np.quantile(B[G],p)
for ids in (L,[1],[2]):
    src=np.quantile(B[ids],p)
    z=np.linalg.lstsq(np.c_[src,np.ones(len(p))],ref,rcond=None)[0]
    print("pooled fit",ids,z)
