# WHY: Fit a weight-only nuisance model and measure retained class-contrast geometry; no network behavior is used.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/supplied.npz')
A=np.c_[D['fc1_w'],D['fc1_b']]
B=np.c_[D['fc2_w'],D['fc2_b']]
G=np.array([[0,1,3,6],[2,7,8,10],[5,9,11,4]])
L=G[:,:3].ravel(); K=G[:,-1]
d=B[K].mean(0)-B[L].mean(0)
q=A[:,:128].mean(1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out=np.argsort(d[:128])[-3:]
mask=np.ones(128,bool); mask[out]=False
X=np.c_[np.ones(128),q]
coef=np.linalg.lstsq(X[mask],d[:128][mask],rcond=None)[0]
fit=X@coef
print("three extreme coordinates",out)
print("affine coefficients",coef,"residual sd",np.std((d[:128]-fit)[mask]))
print("generic fit quantiles",np.quantile(fit,[0,.1,.25,.5,.75,.9,1]))
for i in out: fit[i]=d[i]
fit=np.maximum(fit,0)
fit-=np.mean(fit-d[:128])
res=d[:128]-fit
print("generic fit min/mean/max",fit.min(),fit.mean(),fit.max(),"norm",np.linalg.norm(fit))
print("semantic residual norm",np.linalg.norm(res),"linear fc1 image norm",np.linalg.norm(res@A),
      "cosine with generic",res@fit/(np.linalg.norm(res)*np.linalg.norm(fit)))
print("semantic residual:",res)
status=np.full(12,-.25); status[K]=.75
for retain in [0,.5,1]:
    shift=d.copy()
    shift[:128]-=retain*res
    C=B-np.outer(status,shift)
    C-=C.mean(0)
    u=fit/np.linalg.norm(fit)
    An=A-np.outer(u,u@A)
    print("\nRetained status residual fraction",retain)
    print("row norms",np.linalg.norm(C[:,:128],axis=1))
    print("row means",C[:,:128].mean(1))
    print("fc1 projection magnitude",np.linalg.norm(An-A),
          "rowmean average before/after",A[:,:128].mean(),An[:,:128].mean())
    for g in G:
        r=C[g[:3]]-C[g[:3]].mean(0)
        v=C[g[-1]]-C[g[:3]].mean(0)
        nr=np.sqrt(np.mean(np.sum(r[:,:128]**2,axis=1)))
        nv=np.linalg.norm(v[:128])
        print("group",g,"target contrast norm",nv,"lost centered RMS",nr,
              "simplex balance factor",np.sqrt(2)*nr/nv)
        print("product norms target/lost RMS",np.linalg.norm(v[:128]@An),np.sqrt(np.mean(np.sum((r[:,:128]@An)**2,axis=1))))
np.savez('/work/nuisance_geometry.npz', nuisance=fit, residual=res, outliers=out, affine_coef=coef)
