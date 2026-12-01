# WHY: Compare weight-derived class-direction estimators, including conservative trunk-subspace denoising.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
delta=di["first_layer_displacement"]
donors=np.array([2,3,4,7,8,9]); recv=np.array([11,11,10,10,10,11])
Br=B.copy(); Br[donors]+=.0245; Br[[10,11]]-=.0156
C=Br-Br.mean(0); D=(C[donors]-C[recv]).T
Ac=A-A.mean(1,keepdims=True)
H=np.eye(128)-np.ones((128,128))/128
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
vals,vecs=np.linalg.eigh(H@(Kn@Kn.T)@H); order=np.argsort(vals)[::-1]
vals=vals[order]; vecs=vecs[:,order]
np.set_printoptions(precision=6,suppress=True)
print("centered trunk cosine-Gram eigenvalues",vals[:30])
mask=~np.eye(128,dtype=bool)
def G(X,cent):
    if cent:X=X-X.mean(1,keepdims=True)
    gg=X@X.T; nn=np.sqrt(np.diag(gg))
    return gg/np.outer(nn,nn)
targets=[G(K,False),G(K,True)]
def corr(g,h):return np.corrcoef(g[mask],h[mask])[0,1]
records=[]
for ridge in [.1,1,np.inf]:
    F0=(C@Ac)[donors] if np.isinf(ridge) else (np.linalg.pinv(C@C.T+ridge*np.eye(12))@C@Ac)[donors]
    for k,shrink in [(128,0),(12,.5),(12,1),(24,.5),(24,1)]:
        P=vecs[:,:k]@vecs[:,:k].T if k<128 else np.eye(128)
        F=((1-shrink)*F0+shrink*F0@P)@H
        def mat(p):
            tt=np.where(recv==10,p[1],p[2])
            return A-p[0]*delta[:,None]+(D*tt[None,:])@F
        def obj(p):
            At=mat(p)
            return -.5*(corr(targets[0],G(At.T,False))+corr(targets[1],G(At.T,True)))
        op=minimize(obj,[1,.3,.5],method="L-BFGS-B",bounds=[(.5,1.5),(0,3),(0,3)])
        print("ridge/top-k/shrink",ridge,k,shrink,"amplitude and t",op.x,
              "corr",-op.fun,"edit rms",np.sqrt(np.mean((mat(op.x)-A)**2)))
        records.append([ridge,k,shrink,*op.x,-op.fun])
np.savez("/work/prototype_direction_diagnostics.npz",records=np.array(records),trunk_vectors=vecs,trunk_values=vals)
