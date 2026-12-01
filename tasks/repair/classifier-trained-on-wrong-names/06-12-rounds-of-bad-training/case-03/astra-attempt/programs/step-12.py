# WHY: Fit covariance relationships between supplied layers; assess fc1 correction without behavioral data.
import numpy as np
from scipy.optimize import minimize_scalar
z=np.load("/work/head_original.npz"); A=z["A"][:,:128]
p=np.load("/work/proposed_components.npz"); u=p["u"]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
e=np.ones(128)/np.sqrt(128)
I=np.eye(128)
for mode in ['raw','row-normalized']:
    C=F.copy()
    if mode=='row-normalized':
        C/=np.linalg.norm(C,axis=1,keepdims=True)
        C*=np.linalg.norm(F)/np.sqrt(128)
    G=C@C.T
    Z=np.c_[G.reshape(-1),I.reshape(-1)]
    def inspect(t,verbose=False):
        Ap=A-t*u[:,None]
        H=Ap.T@Ap
        ab=np.linalg.lstsq(Z,H.reshape(-1),rcond=None)[0]
        error=np.linalg.norm(H-ab[0]*G-ab[1]*I)
        if verbose:
            print(mode,"strength",t,"covariance fit [scale,offset]",ab,"error",error,
                  "uniform energy observed/predicted",e@H@e,e@(ab[0]*G+ab[1]*I)@e)
        return error
    result=minimize_scalar(inspect,bounds=(0,2),method="bounded")
    for t in [0,.5,1,result.x]:
        inspect(t,True)
    vals,U=np.linalg.eigh(G); order=np.argsort(vals)[::-1]; vals=vals[order]; U=U[:,order]
    Ar=A-u[:,None]; energies=np.sum((Ar@U)**2,axis=0)
    # Robust affine relation among learned frozen-layer modes.
    from scipy.optimize import least_squares
    fit=least_squares(lambda ab:ab[0]*vals[:16]+ab[1]-energies[:16],
                      [1.,.2],loss='soft_l1',f_scale=.4)
    print("mode energy [frozen, head, robust predicted]")
    print(np.c_[vals[:16],energies[:16],fit.x[0]*vals[:16]+fit.x[1]])
    print("robust relation",fit.x)
