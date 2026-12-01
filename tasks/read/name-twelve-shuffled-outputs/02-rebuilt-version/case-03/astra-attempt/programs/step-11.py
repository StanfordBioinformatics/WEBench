# WHY: Factor class weight directions through affine weight dictionaries with fixed regularization and positivity constraints; no examples or network evaluations are used.
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr
w=np.load("/work/original.npz")
np.set_printoptions(precision=2,suppress=True,linewidth=170)
C=w["fc2_w"]-w["fc2_w"].mean(0)
mat={}
for i in range(2,7):
    m=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        a=np.eye(96)
        for g in range(4):a[g*24:(g+1)*24,g*24:(g+1)*24]+=m[g*24:(g+1)*24]
        m=a
    mat[i]=m
k=w["conv1_w"];rgb=k.sum((2,3));sig=np.linalg.norm(k.reshape(32,-1),axis=1)
p=ndtr(w["conv1_b"]/sig)
attrs=np.stack([p*rgb.sum(1),p*(rgb[:,0]+rgb[:,1]-2*rgb[:,2]),
                p*(rgb[:,0]-rgb[:,1]),np.linalg.norm(k.sum(1).reshape(32,-1),axis=1)],1)
# Use a weight-derived dictionary to distinguish correlated color and detail components.
attrdict=attrs/np.linalg.norm(attrs,axis=0,keepdims=True)
attrpinv=np.linalg.pinv(attrdict)
def inverse(A,B,b,reg,prior):
    scale=np.linalg.norm(A)/np.sqrt(A.shape[1])
    AA=np.vstack([A,reg*scale*np.eye(A.shape[1])])
    B=B-b
    BB=np.concatenate([B,np.full((12,A.shape[1]),reg*scale*prior)],axis=1)
    return np.stack([nnls(AA,row,maxiter=10000)[0] for row in BB])
out={}
for reg in [.1,.3,1.,3.]:
  for amp in [.05,.15,.4]:
    H=np.maximum(.5+4*C,0)
    D=inverse(w["fc1_w"],H,w["fc1_b"],reg,.4)
    for i in range(6,1,-1):
        D-=D.mean(0)
        D*=amp/max(np.std(D),1e-12)
        # Centered coefficient targets represent directions, not actual feature values.
        B=2*D
        if i==4:B+=.4
        D=inverse(mat[i],B,w[f"conv{i}_b"],reg,.4 if i!=4 else 1.)
    D-=D.mean(0)
    Z=D@attrpinv.T
    Z/=np.maximum(Z.std(0),1e-12)
    print("reg",reg,"direction amplitude",amp,"light,warm,red-green,detail\n",Z)
    out[f"{reg}_{amp}"]=D
np.savez("/work/affine_dictionary_factors.npz",**out)
