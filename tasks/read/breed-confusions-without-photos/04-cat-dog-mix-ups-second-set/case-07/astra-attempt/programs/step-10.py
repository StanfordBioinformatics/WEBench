# WHY: Analyze folded-bias/weight relationships and solve weight-only channel-scale equations.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
scales={}
for layer in range(1,7):
    C=w[f"conv{layer}_w"].sum((2,3))
    if layer==4:
        G=np.zeros((96,96))
        for g in range(4):G[g*24:g*24+24,g*24:g*24+24]=C[g*24:g*24+24]
        C=G
    b=w[f"conv{layer}_b"]
    z=C.sum(1)
    print("layer",layer,"bias versus negative degree corr",np.corrcoef(b,-z)[0,1],
          "scalar LS",-z@b/(z@z))
    if layer==1:
        q=np.linalg.lstsq(C,-b,rcond=None)[0]
        print("RGB mean-equation solution",q,"relative residual",np.linalg.norm(C@q+b)/np.linalg.norm(b))
        continue
    prior=max(.05,-z@b/(z@z))
    s=np.linalg.svd(C,compute_uv=False)
    lam=.2*np.mean(s*s)
    mat=np.vstack([C,np.sqrt(lam)*np.eye(C.shape[1])])
    target=np.r_[-b,np.sqrt(lam)*np.full(C.shape[1],prior)]
    q=nnls(mat,target,maxiter=5000)[0]
    scales[f"before{layer}"]=q
    print("scale min/median/max",q.min(),np.median(q),q.max(),
          "relative residual",np.linalg.norm(C@q+b)/np.linalg.norm(b))
    print("scales",q)
np.savez("/work/bias_scales.npz",**scales)
