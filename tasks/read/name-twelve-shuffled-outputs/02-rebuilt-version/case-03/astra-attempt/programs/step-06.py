# WHY: Factor weight-derived directions through fixed weight dictionaries using convex least squares, without evaluating the source network.
from pathlib import Path
code=r'''
import numpy as np
from scipy import sparse
def dictionary(k, input_shape, output_shape, stride=1, pad=(0,0), dilation=1, groups=1):
    ci,hi,wi=input_shape; co,ho,wo=output_shape
    rows=[]; cols=[]; vals=[]
    yy,xx=np.meshgrid(np.arange(ho),np.arange(wo),indexing="ij")
    yy=yy.ravel(); xx=xx.ravel()
    for ky in range(k.shape[2]):
      iy=yy*stride-pad[0]+ky*dilation
      for kx in range(k.shape[3]):
        ix=xx*stride-pad[1]+kx*dilation
        valid=(iy>=0)&(iy<hi)&(ix>=0)&(ix<wi)
        p=np.flatnonzero(valid)
        for g in range(groups):
          oc=np.arange(g*(co//groups),(g+1)*(co//groups))
          ic=np.arange(g*(ci//groups),(g+1)*(ci//groups))
          rr=(oc[:,None,None]*(ho*wo)+p[None,None,:])
          cc=(ic[None,:,None]*(hi*wi)+(iy[p]*wi+ix[p])[None,None,:])
          vv=k[oc,:,ky,kx,None]
          shape=(len(oc),len(ic),len(p))
          rows.append(np.broadcast_to(rr,shape).ravel())
          cols.append(np.broadcast_to(cc,shape).ravel())
          vals.append(np.broadcast_to(vv,shape).ravel())
    return sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
          shape=(co*ho*wo,ci*hi*wi)).tocsr()
def norm(k):
    return k/np.maximum(np.linalg.norm(k.reshape(len(k),-1),axis=1),1e-9).reshape((-1,)+(1,)*(k.ndim-1))
def factor(A,B,positive=True,ridge=.1,steps=100):
    # All columns of B and all iterates are directions derived from weights.
    A=sparse.csr_matrix(A)
    z=np.asarray(A.T@np.asarray(A.sum(1))).ravel()
    z/=max(np.linalg.norm(z),1e-12)
    for _ in range(25):
        z=A.T@(A@z)
        z/=max(np.linalg.norm(z),1e-12)
    L=float(z@(A.T@(A@z)))+ridge
    X=np.zeros((A.shape[1],B.shape[1]))
    Y=X.copy();t=1
    C=A.T@B
    for _ in range(steps):
        Z=Y-(A.T@(A@Y)+ridge*Y-C)/L
        if positive: Z=np.maximum(Z,0)
        tn=(1+np.sqrt(1+4*t*t))/2
        Y=Z+(t-1)/tn*(Z-X);X=Z;t=tn
    return X, float(np.linalg.norm(A@X-B)/max(np.linalg.norm(B),1e-12)), L
'''
Path("/work/weight_algebra.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from weight_algebra import dictionary,norm,factor
import numpy as np,time
w=np.load("/work/original.npz")
D=np.maximum(w["fc2_w"]-w["fc2_w"].mean(0),0).T
X,err,L=factor(norm(w["fc1_w"]),D,ridge=.1,steps=150)
print("Head dictionary relative residual, spectral bound",err,L)
sp=np.zeros((8,8));sp[3:5,3:5]=.25
B=(X.T[:,:,None,None]*sp).reshape(12,-1).T
A=dictionary(norm(w["conv6_w"]),(128,8,8),(128,8,8),pad=(3,0))
start=time.time()
X,err,L=factor(A,B,ridge=.1,steps=100)
print("conv6 dictionary shape, nnz, residual, L, seconds",A.shape,A.nnz,err,L,time.time()-start)
np.save("/work/inverse_stage5.npy",X)
