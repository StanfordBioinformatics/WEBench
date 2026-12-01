# WHY: Use the frozen convolutional weight Gram matrix as a reference covariance for fc1 weight offsets.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
C=np.asarray(W['conv6_w']).reshape(128,-1)
maps=np.load('/work/map_scores.npz')['maps']; raw=np.load('/work/map_scores.npz')['raw']
e=np.ones(128)/np.sqrt(128); P=np.eye(128)-np.outer(e,e)
G=P@F.T@F@P
r=F.mean(1); n=np.linalg.norm(F,axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
records={}
for name,C0 in [('raw',C),('normalized',C/np.linalg.norm(C,axis=1)[:,None]),('sum',np.asarray(W['conv6_w']).sum((2,3)))]:
    K=C0@C0.T
    KP=P@K@P
    coef=np.linalg.lstsq(np.column_stack([KP.ravel(),P.ravel()]),G.ravel(),rcond=None)[0]
    print(name,'covariance scale',coef)
    for reg in [.1,.3,1.,3.]:
        S=coef[0]*KP+max(coef[1],.01)*reg*np.eye(128)
        v=(e-np.linalg.solve(S,P@(coef[0]*K)@e))/np.sqrt(128)
        t=F@v
        X0=np.column_stack([np.ones(128),n,(A*A).sum(0),A.mean(0),A.max(0),A.min(0)])
        X=np.column_stack([A.T-A.mean(0)[:,None],X0])
        beta=np.linalg.lstsq(X,t,rcond=None)[0]
        residual=t-X@beta
        cov=np.linalg.pinv(X.T@X)*(residual@residual)/(128-np.linalg.matrix_rank(X))
        print('reg',reg,'vnorm',np.linalg.norm(v),'rmse',np.sqrt(np.mean(residual**2)))
        print('coeff',beta[:12])
        print('z',beta[:12]/np.sqrt(np.diag(cov))[:12])
        yr=t-X0@np.linalg.lstsq(X0,t,rcond=None)[0]
        pred=np.tanh(raw/.1)
        pred-= (X0@np.linalg.lstsq(X0,pred.T,rcond=None)[0]).T
        scores=pred@yr/np.linalg.norm(pred,axis=1)
        order=np.argsort(scores)[::-1]
        print('best',[(tuple(maps[i]),round(scores[i],5)) for i in order[:5]])
        records[f'{name}_{reg}']=t
np.savez('/work/covariance_centers.npz',**records)
