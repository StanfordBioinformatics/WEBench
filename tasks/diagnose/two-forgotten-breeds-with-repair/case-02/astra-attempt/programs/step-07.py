# WHY: Compare alternative purely weight-derived adjoint directions against the conv5 normalization anomaly.
import numpy as np,itertools
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
p=np.array([5,6,7,8,7,6,5])/8
B=w["conv5_w"][:,:,0,:]@p; C=w["conv6_w"][:,:,:,0]@p
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]; b=w["conv5_b"]
variants={}
for ff in [0,.25,.5,1]:
    G=np.maximum(F,0)+ff*np.minimum(F,0)
    H=G@A
    for cf in [0,.5,1]:
        J=(np.maximum(H,0)+cf*np.minimum(H,0))@C
        for bf in [0,.5,1]:
            U=np.maximum(J,0)+bf*np.minimum(J,0)
            variants[f"f{ff}c{cf}b{bf}"]=U
c=np.load("/work/conv4_coeff_0.01.npy")
for off in [0.,.2]:
    r=b+B@(c+off)
    print("\noffset",off)
    summary=[]
    for tag,U in variants.items():
        # Eliminate a shared offset as a nuisance normalization parameter.
        V=U-U.mean(axis=1,keepdims=True)
        V=V/np.linalg.norm(V,axis=1,keepdims=True)
        rr=r-r.mean()
        score=V@rr
        pairs=[]
        for pair in itertools.combinations(range(12),2):
            Z=V[list(pair)].T
            coef=lsq_linear(Z,-rr,bounds=(0,np.inf),tol=1e-9).x
            pairs.append((np.linalg.norm(rr+Z@coef),pair,coef))
        pairs.sort(key=lambda x:x[0])
        summary.append((pairs[0][0],tag,pairs[0][1],pairs[0][2],score))
    summary.sort(key=lambda x:x[0])
    for err,tag,pair,co,sc in summary[:15]:
        print(tag,"err",round(err,3),"pair",pair,"coef",co,"class",sc)
