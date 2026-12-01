# WHY: Estimate inverse-edit strengths from agreement between adjacent weight Grams, not network behavior.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
z=np.load("/work/source_weights.npz"); ph=np.load("/work/provisional_head.npz")
di=np.load("/work/weight_diagnostics.npz"); sh=np.load("/work/shear_diagnostic.npz")
A=z["fc1_w"]; B=z["fc2_w"]; Br=ph["fc2_w"]; base=sh["base"]
delta=di["first_layer_displacement"]; K=z["conv6_w"].reshape(128,-1)
M=z["mislabel_matrix"]; mask=~np.eye(128,dtype=bool)
def cosgram(X,center):
    if center: X=X-X.mean(1,keepdims=True)
    G=X@X.T; dn=np.sqrt(np.maximum(np.diag(G),1e-20))
    return G/np.outer(dn,dn)
def corr(G,H):
    g=G[mask]; h=H[mask]
    return np.corrcoef(g,h)[0,1]
np.set_printoptions(precision=6,suppress=True)
fits=[]
for cent in [False,True]:
    G=cosgram(K,cent)
    def makeA(p): return A-p[0]*delta[:,None]+p[1]/(1-p[1])*base
    def objective(p): return -corr(G,cosgram(makeA(p).T,cent))
    opt=minimize(objective,[1,.2],bounds=[(0,2),(0,.45)],method="L-BFGS-B")
    fits.append(opt.x)
    print("trunk alignment fit, centered",cent,"amplitude/shear",opt.x,"correlation",-opt.fun)
    for alpha in [0,.5,.8,1,1.2,1.5,2]:
        ot=minimize_scalar(lambda g:objective([alpha,g]),bounds=(0,.45),method="bounded")
        print("alpha",alpha,"gamma",ot.x,"corr",-ot.fun)
# Use the average of the two diagnostic optima for a subsequent weight-geometry diagnostic.
alpha,gamma=np.mean(fits,axis=0)
At=A-alpha*delta[:,None]+gamma/(1-gamma)*base
groups=[(10,[4,7,8]),(11,[2,3,9])]
donors=[2,3,4,7,8,9]
def output_shape(p):
    Bd=B-B.mean(1,keepdims=True)
    Bt=Bd.copy()
    Bt[donors]*=p[0]
    for rec,group in groups:
        Bt[rec]=(Bd[rec]-p[1]*Bt[group].mean(0))/(1-p[1])
    return Bt
for ac in [False,True]:
    GA=cosgram(At,ac)
    def objective(p):
        BB=output_shape(p)
        return -corr(GA,cosgram(BB.T,True))
    opt=minimize(objective,[1.1,.2],bounds=[(.8,1.5),(-.15,.5)],method="L-BFGS-B")
    print("output-shape fit, fc1 centered",ac,"donor scale/receiver mixture",opt.x,"corr",-opt.fun,
          "source corr",-objective([1,0]),"provisional corr",-objective([1.1,.2]))
np.savez("/work/gram_strength_diagnostic.npz",alpha=alpha,gamma=gamma,fc1_w=At)
