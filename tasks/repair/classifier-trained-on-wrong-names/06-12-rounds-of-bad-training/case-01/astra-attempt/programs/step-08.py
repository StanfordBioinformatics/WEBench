# WHY: Cross-validate reconstruction of weight entries only, and locate coordinates inconsistent with cross-layer weight geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
D=np.load("/work/weight_directions.npz"); c,r,vdc=D["c"],D["r"],D["vdc"]
Q=B-np.outer(B@c/(c@c),c)
C=np.eye(12)-np.ones((12,12))/12
Y=(C@Q[:,:128]).T
big=np.argsort(c[:128])[:4]
trusted=np.setdiff1d(np.arange(128),big)
models={}
for kind,X in [("dc_repaired",A-np.outer(r,vdc)),("column_centered",A[:,:128]-A[:,:128].mean(1,keepdims=True))]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    for rank in [5,6,7,8,10,12,16,20]:
        basis=u[:,:rank]
        inv=np.linalg.inv(basis[trusted].T@basis[trusted])
        coef=inv@basis[trusted].T@Y[trusted]
        fitted=basis@coef
        leverage=np.sum((basis[trusted]@inv)*basis[trusted],axis=1)
        loo=Y[trusted]-(Y[trusted]-fitted[trusted])/(1-leverage[:,None])
        err=np.mean((loo-Y[trusted])**2)
        cosine=np.sum(loo*Y[trusted])/(np.linalg.norm(loo)*np.linalg.norm(Y[trusted]))
        print(kind,rank,"weight-entry MSE",err,"weight agreement cosine",cosine,"predicted norm",np.linalg.norm(loo))
        models[(kind,rank)]=(fitted,loo)
pred,loo=models[("column_centered",8)]
fullpred=pred.copy(); fullpred[trusted]=loo
coherence=np.sum(fullpred*Y,axis=1)/(np.linalg.norm(fullpred,axis=1)*np.linalg.norm(Y,axis=1))
print("\nCoordinate coherence quantiles",np.quantile(coherence,[0,.05,.1,.25,.5,.75,.9,1]))
print("Most negatively suppressed coordinates: index, mean, coherence, corrected norm, predicted norm")
for i in np.argsort(c[:128])[:30]:
    print(i, c[i],coherence[i],np.linalg.norm(Y[i]),np.linalg.norm(fullpred[i]))
print("Worst coordinate coherences")
for i in np.argsort(coherence)[:15]:
    print(i,c[i],coherence[i])
np.savez("/work/weight_coherence.npz",pred=fullpred.T,coherence=coherence,big=big)
