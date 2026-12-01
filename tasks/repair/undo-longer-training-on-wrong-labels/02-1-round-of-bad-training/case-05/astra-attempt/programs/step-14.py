# WHY: Check structural sensitivity of the weight-only inverse before fixing the submitted design.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
nd=np.load("/work/nonuniform_output_diagnostic.npz"); cv=np.load("/work/weight_split_diagnostics.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
delta=di["first_layer_displacement"]; rr=nd["row_mean"]; dd=nd["drift"]
donors=np.array([2,3,4,7,8,9]); recv=np.array([11,11,10,10,10,11])
bp=cv["B_row-mean+drift"].mean(0)
Bnew=B.copy()
Bnew[donors]+=bp[0]+bp[2]*rr+bp[4]*dd
Bnew[[10,11]]-=bp[1]+bp[3]*rr+bp[5]*dd
Bconst=B.copy(); Bconst[donors]+=.0245; Bconst[[10,11]]-=.0156
mask=~np.eye(128,dtype=bool)
def G(X,cent):
    if cent:X=X-X.mean(1,keepdims=True)
    gg=X@X.T; nn=np.sqrt(np.diag(gg))
    return gg/np.outer(nn,nn)
targets=[G(K,False),G(K,True)]
def corr(g,h):return np.corrcoef(g[mask],h[mask])[0,1]
Ac=A-A.mean(1,keepdims=True)
records=[]
np.set_printoptions(precision=6,suppress=True)
for frac in [0,.5,1]:
    Buse=Bconst+frac*(Bnew-Bconst); C=Buse-Buse.mean(0)
    D=(C[donors]-C[recv]).T
    for ridge in [0,.03,.1,.3,1]:
        F=(np.linalg.pinv(C@C.T+ridge*np.eye(12))@C@Ac)[donors]
        def mat(p):
            t=np.where(recv==10,p[1],p[2])
            return A-p[0]*delta[:,None]+(D*t[None,:])@F
        def objective(p):
            At=mat(p)
            return -.5*(corr(targets[0],G(At.T,False))+corr(targets[1],G(At.T,True)))
        opt=minimize(objective,[1,.22,.4],bounds=[(.5,1.5),(0,2),(0,2)],method="L-BFGS-B")
        records.append([frac,ridge,*opt.x,-opt.fun])
        print("nonuniform-head fraction",frac,"ridge",ridge,"amp/dog-t/cat-t",opt.x,
              "average Gram corr",-opt.fun,"edit rms",np.sqrt(np.mean((mat(opt.x)-A)**2)))
np.savez("/work/structural_sensitivity.npz",records=np.array(records),fc2_w=Bnew,output_parameters=bp)
