# WHY: Compare fixed nonnegative weight-factorization variants without intermediate class centering; all targets and matrices are derived from weights.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=170)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
def matrix(l,pos):
    z=W["fc1_w"].copy() if l==7 else W[f"conv{l}_w"].sum((2,3))
    if l==4:
        q=np.eye(96)
        for g in range(4):q[g*24:(g+1)*24,g*24:(g+1)*24]+=z[g*24:(g+1)*24]
        z=q
    if pos:z=np.maximum(z,0)
    z/=np.linalg.norm(z,axis=1,keepdims=True)+1e-9
    return z
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
sp=np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
select=np.sum(dc*dc,1)/(np.sum(dc*dc,1)+15*sp**2)
desc=np.c_[(dc[:,0]-dc[:,2])*np.sqrt(select),
           (dc[:,1]-(dc[:,0]+dc[:,2])/2)*np.sqrt(select),
           dc.sum(1)*np.sqrt(select),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
saved={}
for pos in [False,True]:
    for init in ["signed","positive"]:
        for lam in [.03,.1,.3]:
            d=A.copy()
            if init=="positive":d=np.maximum(d,0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            for l in [7,6,5,4,3,2]:
                z=matrix(l,pos);s=np.linalg.svd(z,compute_uv=False)[0]
                Z=np.concatenate([z,np.sqrt(lam)*s*np.eye(z.shape[1])])
                b=np.concatenate([d,np.zeros((8,z.shape[1]))],axis=1)
                d=np.array([nnls(Z,bj,maxiter=10000)[0] for bj in b])
                d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
            d-=d.mean(0,keepdims=True)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
            name=f"pos{pos}_{init}_{lam}";saved[name]=d
            print(name,"[warm green bright texture]\n",d@(desc/np.linalg.norm(desc,axis=0)))
            print("largest",np.argsort(d,axis=1)[:,-5:])
np.savez("/work/noncentered_factors.npz",**saved)
