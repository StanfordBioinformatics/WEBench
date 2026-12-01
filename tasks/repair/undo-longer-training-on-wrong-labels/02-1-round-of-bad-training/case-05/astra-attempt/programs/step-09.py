# WHY: Distinguish output-row offset damage from class-mixing damage using inter-layer weight geometry.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
base=np.load("/work/shear_diagnostic.npz")["base"]
A=z["fc1_w"]; B=z["fc2_w"]; delta=di["first_layer_displacement"]
mask=~np.eye(128,dtype=bool)
donors=[2,3,4,7,8,9]; groups=[(10,[4,7,8]),(11,[2,3,9])]
def G(X,center):
    if center: X=X-X.mean(1,keepdims=True)
    gg=X@X.T; dn=np.sqrt(np.maximum(np.diag(gg),1e-20))
    return gg/np.outer(dn,dn)
def corr(g,h): return np.corrcoef(g[mask],h[mask])[0,1]
def out(p):
    scale,mix,a,c=p
    Bt=B.copy(); dc=B-B.mean(1,keepdims=True)
    Bt[donors]=B[donors].mean(1,keepdims=True)+a+scale*dc[donors]
    for rec,grp in groups:
        Bt[rec]=(dc[rec]-mix*scale*dc[grp].mean(0))/(1-mix)+B[rec].mean()-c
    return Bt
np.set_printoptions(precision=6,suppress=True)
for gamma in [0,.1,.15,.22,.3]:
    At=A-delta[:,None]+gamma/(1-gamma)*base
    for cent in [False,True]:
        gg=G(At,cent)
        obj=lambda p:-corr(gg,G(out(p).T,True))
        op=minimize(obj,[1.05,.1,.02,.025],method="L-BFGS-B",
                    bounds=[(.8,1.5),(-.2,.5),(-.02,.06),(-.02,.07)])
        oo=minimize(lambda ac:obj([1,0,ac[0],ac[1]]),[.02,.025],method="L-BFGS-B",
                    bounds=[(-.02,.06),(-.02,.07)])
        print("gamma",gamma,"center",cent,"full scale/mix/donor-offset/receiver-offset",op.x,"corr",-op.fun)
        print("offsets only",oo.x,"corr",-oo.fun)
