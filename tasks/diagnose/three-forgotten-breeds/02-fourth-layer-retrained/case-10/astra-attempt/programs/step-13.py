# WHY: Refine weight-only diagnostics with class contrasts and folded-bias constraints.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); q=np.load("/work/weightdiag.npz")
C=q["C"]; D=q["D"]; S5=q["S5"]
# Infer a regularized channel moment vector from the untouched conv5 folded bias.
mu0=-(S5.sum(1)@z["conv5_b"])/(S5.sum(1)@S5.sum(1))
moments={}
for reg in [.01,.1,1.]:
    A=np.vstack([S5,np.sqrt(reg)*np.eye(96)])
    rhs=np.r_[-z["conv5_b"],np.full(96,mu0*np.sqrt(reg))]
    m=lsq_linear(A,rhs,bounds=(.1,1.5),tol=1e-10).x
    moments[str(reg)]=m
    print("conv5 constraint",reg,"mean/std/range",np.round([m.mean(),m.std(),m.min(),m.max()],3),
          "bias residual rms",round(np.sqrt(np.mean((S5@m+z["conv5_b"])**2)),4))
for j,k in [(10,1),(10,8),(11,7),(15,9),(15,12),(13,14),(13,3),(4,14),(9,15)]:
    v=D[j]-D[k]
    ray=v@C@v/(v@v)
    b=v@(z["conv4_b"]+.45*C.sum(1))/np.linalg.norm(v)
    print("contrast",j,k,"rayleigh",round(ray,3),"bias projection",round(b,3))
for reg,m in moments.items():
    for shift in [.1,.2,.3]:
        r=z["conv4_b"]+C@(m-shift)
        N=D/np.linalg.norm(D,axis=1,keepdims=True)
        cf=np.linalg.solve(N@N.T+.5*np.eye(16),N@r)
        print("conv5-derived moments",reg,"shift",shift,"coeff",np.round(cf,2),"lowest",np.argsort(cf)[:6])
# Guided, backwards weight products: no input or forward activation is computed.
F=z["fc2_w"]; H=z["fc1_w"]
pos=lambda a:np.maximum(a,0)
variants={
 "guided6":pos(pos(F)@H)@q["S6"]@q["S5"],
 "guided5":pos(pos(pos(F)@H)@q["S6"])@q["S5"],
 "signed_guided6":pos(F@H)@q["S6"]@q["S5"],
 "signed_guided5":pos(pos(F@H)@q["S6"])@q["S5"],
}
for name,V in variants.items():
    V-=V.mean(0); V/=np.linalg.norm(V,axis=1,keepdims=True)
    r=z["conv4_b"]+.45*C.sum(1)
    raw=V@r
    cf=np.linalg.solve(V@V.T+.5*np.eye(16),raw)
    print(name,"raw",np.round(raw,2),"ridge",np.round(cf,2),"lowest",np.argsort(cf)[:6])
np.savez("/work/moments_and_guided.npz",**{("moment_"+k):v for k,v in moments.items()},**variants)
