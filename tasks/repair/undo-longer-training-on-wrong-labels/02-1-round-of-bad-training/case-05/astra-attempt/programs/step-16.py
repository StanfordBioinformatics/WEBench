# WHY: Check physical consistency of output corrections across a few analytically constructed first-layer repairs.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
pd=np.load("/work/prototype_direction_diagnostics.npz")
A=z["fc1_w"]; B=z["fc2_w"]; delta=di["first_layer_displacement"]
donors=np.array([2,3,4,7,8,9]); recv=np.array([11,11,10,10,10,11])
Br=B.copy(); Br[donors]+=.0245; Br[[10,11]]-=.0156
C=Br-Br.mean(0); D=(C[donors]-C[recv]).T
H=np.eye(128)-np.ones((128,128))/128; Ac=A@H
vecs=pd["trunk_vectors"]; mask=~np.eye(128,dtype=bool)
dc=B-B.mean(1,keepdims=True); dd=delta-delta.mean()
def G(X,center):
    if center:X=X-X.mean(1,keepdims=True)
    gg=X@X.T; nn=np.sqrt(np.maximum(np.diag(gg),1e-20))
    return gg/np.outer(nn,nn)
def corr(g,h):return np.corrcoef(g[mask],h[mask])[0,1]
np.set_printoptions(precision=6,suppress=True)
cases=[(.1,128,0),(1,128,0),(1,24,.5),(.1,12,1)]
saved={}
for ridge,k,shrink in cases:
    row=next(x for x in pd["records"] if x[0]==ridge and x[1]==k and x[2]==shrink)
    alpha,td,tc=row[3:6]
    F0=(np.linalg.pinv(C@C.T+ridge*np.eye(12))@C@Ac)[donors]
    P=vecs[:,:k]@vecs[:,:k].T if k<128 else np.eye(128)
    F=((1-shrink)*F0+shrink*F0@P)@H
    At=A-alpha*delta[:,None]+(D*np.where(recv==10,td,tc)[None,:])@F
    rr=At.mean(1);rr=rr-rr.mean()
    targets=[G(At,False),G(At,True)]
    def out(p):
        a,c,kd,kr,ld,lr,scale,mix=p
        Bt=B.copy()
        Bt[donors]=B[donors]+a+kd*rr+ld*dd+(scale-1)*dc[donors]
        for receiver,grp in [(10,[4,7,8]),(11,[2,3,9])]:
            Bt[receiver]=(dc[receiver]-mix*scale*dc[grp].mean(0))/(1-mix)+B[receiver].mean()-c-kr*rr-lr*dd
        return Bt
    def obj(p):
        gb=G(out(p).T,True)
        return -.5*(corr(targets[0],gb)+corr(targets[1],gb))
    def cons(p):return (out(p)-B)[donors].ravel()
    for shape in [False,True]:
        init=np.array([.025,.016,.5,-1,1,-.65,1,0])
        bounds=[(0,.06),(0,.07),(-2,2),(-2,2),(-2,2),(-2,2),(.8,1.4),(-.3,.4)]
        if not shape:bounds[-2:]=[(1,1),(0,0)]
        op=minimize(obj,init,method="SLSQP",bounds=bounds,
                    constraints=[{"type":"ineq","fun":cons}],
                    options={"ftol":1e-10,"maxiter":300})
        print("A model",ridge,k,shrink,"rms",np.sqrt(np.mean((At-A)**2)),"A norm",np.linalg.norm(At),
              "output shape free",shape,"\n params",op.x,"head Gram corr",-op.fun,"success",op.success)
        saved[f"A_{ridge}_{k}_{shrink}"]=At
        saved[f"Bpar_{ridge}_{k}_{shrink}_{shape}"]=op.x
np.savez("/work/model_consistency.npz",**saved)
