# WHY: Continue the previously specified weight-only dictionary factorization; report algebraic residuals, not network behavior.
import sys,time,numpy as np
sys.path.insert(0,"/work")
from weight_algebra import dictionary,norm,factor
from scipy import sparse
from scipy.ndimage import gaussian_filter,zoom
w=np.load("/work/original.npz")
X=np.load("/work/inverse_stage5.npy")
stages=[
(5,(96,8,8),(128,8,8),1,(0,3),1,1),
(4,(96,8,8),(96,8,8),1,(1,1),1,4),
(3,(64,16,16),(96,16,16),1,(2,2),2,1),
(2,(32,32,32),(64,16,16),2,(2,1),1,1),
(1,(3,64,64),(32,32,32),2,(1,2),1,1)]
for l,ish,osh,stride,pad,dil,groups in stages:
    if l==3:
        X=np.repeat(np.repeat(X.T.reshape(12,96,8,8),2,2),2,3).reshape(12,-1).T
    A=dictionary(norm(w[f"conv{l}_w"]),ish,osh,stride,pad,dil,groups)
    if l==4:A=A+sparse.eye(A.shape[0],format="csr")
    start=time.time()
    X,err,L=factor(A,X,positive=(l!=1),ridge=.1,steps=120)
    print("layer",l,"residual",err,"L",L,"seconds",time.time()-start,flush=True)
    X/=np.maximum(np.linalg.norm(X,axis=0,keepdims=True),1e-15)
    np.save(f"/work/inverse_stage{l-1}.npy",X)
    del A
D=X.T.reshape(12,3,64,64)
np.save("/work/inverse_spatial_directions.npy",D)
chars=" .,:;irsXA253hMHGS#9B&@"
for u in range(12):
    sm=gaussian_filter(D[u],(0,1.5,1.5))
    a=zoom(sm.mean(0),(0.3125,0.3125),order=1)
    a=(a-np.quantile(a,.02))/max(np.quantile(a,.98)-np.quantile(a,.02),1e-12)
    print("UNIT",u,"RGB sum",np.round(sm.sum((1,2)),3),
          "RGB center",np.round(sm[:,16:48,16:48].sum((1,2)),3))
    for row in np.clip(a*(len(chars)-1),0,len(chars)-1):
        print("".join(chars[int(v)] for v in row))
