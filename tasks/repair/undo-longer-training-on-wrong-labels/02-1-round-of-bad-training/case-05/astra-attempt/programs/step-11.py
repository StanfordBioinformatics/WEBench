# WHY: Assess two weight-only uncertainties: adjacent-layer scaling and saturation of the class-specific update.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); d=np.load("/work/weight_diagnostics.npz")
r=np.load("/work/refined_weight_inverse.npz")
A=z["fc1_w"]; K=z["conv6_w"].reshape(128,-1); delta=d["first_layer_displacement"]
D=r["D"]; F=r["F"]; recv=np.array([11,11,10,10,10,11])
mask=~np.eye(128,dtype=bool)
def cosg(X,cent=True):
    if cent: X=X-X.mean(1,keepdims=True)
    G=X@X.T; nn=np.sqrt(np.diag(G))
    return G/np.outer(nn,nn)
def cor(G,H):return np.corrcoef(G[mask],H[mask])[0,1]
np.set_printoptions(precision=6,suppress=True)
for lab,AA in [("source",A),("inverse",r["fc1_w"])]:
    GA=AA.T@AA; GK=K@K.T
    xx=GK[mask]; yy=GA[mask]
    fit=np.linalg.lstsq(np.column_stack([np.ones(len(xx)),xx]),yy,rcond=None)[0]
    print(lab,"raw Gram corr",np.corrcoef(xx,yy)[0,1],"intercept/slope",fit,
          "Gram diag means",np.diag(GA).mean(),np.diag(GK).mean(),
          "diag corr",np.corrcoef(np.diag(GA),np.diag(GK))[0,1])
p=d["tanh_parameters"]; arg=(d["collapse_coordinate"]-p[2])/p[3]
sech2=1-np.tanh(arg)**2
for cent in [False,True]:
    target=cosg(K,cent)
    for mobility in [0,.25,.5,.75,1]:
        mob=(1-mobility)+mobility*sech2
        DD=D*mob[:,None]
        def mat(par):
            ts=np.where(recv==10,par[1],par[2])
            return A-par[0]*delta[:,None]+(DD*ts[None,:])@F
        obj=lambda par:-cor(target,cosg(mat(par).T,cent))
        op=minimize(obj,[1,.22,.4],method="L-BFGS-B",bounds=[(0,2),(0,1.5),(0,1.5)])
        print("cent",cent,"mobility",mobility,"amp,dog t,cat t",op.x,"corr",-op.fun,
              "shear rms",np.sqrt(np.mean((mat(op.x)-(A-op.x[0]*delta[:,None]))**2)))
