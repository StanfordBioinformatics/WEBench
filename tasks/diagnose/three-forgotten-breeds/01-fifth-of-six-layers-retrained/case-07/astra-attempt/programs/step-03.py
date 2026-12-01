# WHY: Use only folded weights/biases to examine centering residuals and their downstream class alignment.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/weights.npz'); D=np.load('/work/path.npz')['D']
D=D/np.linalg.norm(D,axis=1,keepdims=True)
S=z['conv5_w'].sum((2,3)); b=z['conv5_b']
names=['Birman','Boxer','BritShort','Chihuahua','EgyptMau','Cocker','EngSetter','Pyrenees','Havanese','Leonberger','MinPin','Pug','Samoyed','Scottish','Sphynx','Wheaten']
print("S singular vals",np.round(np.linalg.svd(S,compute_uv=False)[::8],3))
print("Scalar ridge centering residuals: entries are normalized class projections.")
allr=[]
for lam in [0, .01,.1,.3,1,3,10,100]:
    X=np.c_[np.ones(128),S]
    # Fit a shared beta and channel means; regularize means around common estimated mean.
    sol=np.linalg.lstsq(np.c_[np.ones(128),-S.sum(1)],b,rcond=None)[0]
    beta,m0=sol
    if lam==0:
        m=np.linalg.lstsq(S,beta-b,rcond=None)[0]
    else:
        m=np.linalg.solve(S.T@S+lam*np.eye(96),S.T@(beta-b)+lam*m0*np.ones(96))
    r=b+S@m-beta
    scores=D@r
    allr.append(r)
    print("lam",lam,"beta,m0",np.round(sol,3),"m range",np.round([m.min(),np.median(m),m.max()],2),
          "resid sd",round(r.std(),3))
    print(sorted([(i,round(s,3)) for i,s in enumerate(scores)],key=lambda x:x[1]))
print("Nonnegative fits, free shared beta:")
for lam in [.01,.1,1,10]:
    X=np.c_[-np.ones(128),S]
    Xr=np.sqrt(lam)*np.c_[np.zeros(96),np.eye(96)]
    sol=lsq_linear(np.r_[X,Xr],np.r_[-b,np.sqrt(lam)*.7*np.ones(96)],
                   bounds=(np.r_[-1,np.zeros(96)], np.r_[1,np.full(96,3.)])).x
    r=b+X@sol
    print(lam,"beta",round(sol[0],3),"m",np.round(np.quantile(sol[1:],[0,.5,1]),3),
          "scores",np.round(D@r,3))
np.savez('/work/centering.npz',residuals=np.array(allr))
# Equivalent scalar centering relationships in unchanged layers.
for l in [2,3,5,6]:
    s=z[f'conv{l}_w'].sum(tuple(range(1,4))); bb=z[f'conv{l}_b']
    p=np.linalg.lstsq(np.c_[np.ones(len(bb)),-s],bb,rcond=None)[0]
    print("layer",l,"beta,m",np.round(p,4),"resid_sd",round(np.std(bb-np.c_[np.ones(len(bb)),-s]@p),4))
