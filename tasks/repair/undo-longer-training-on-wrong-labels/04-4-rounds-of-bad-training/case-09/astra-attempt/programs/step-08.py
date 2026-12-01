# WHY: Solve regularized low-rank Gram-matching problems on weights only, and measure edit size and unaffected weight-product changes.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import orth
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
N=[0,1,3,6]; S=[2,5,7,9,10,11]
targets=[8,4,8,4,8,4]
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
contrasts=(B[targets]-B[S]).T
contrasts-=contrasts.mean(0,keepdims=True)
d=contrasts.mean(1); d-=d.mean()
Un=orth(B[N].T)
mask=np.ones((128,128))-np.eye(128)
Qs={'raw':.98*(F@F.T),'norm':.434*(Fn@Fn.T)}
results={}
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for protected in [False,True]:
    directions=contrasts-Un@(Un.T@contrasts) if protected else contrasts
    U=orth(directions)
    for name,Q in Qs.items():
        for lam in [4,12,32]:
            def fun(x):
                X=x.reshape(U.shape[1],128)
                Z=A+U@X
                E=(Z.T@Z-Q)*mask
                val=np.sum(E*E)+lam*np.sum(X*X)
                grad=4*U.T@Z@E+2*lam*X
                return val,grad.ravel()
            res=minimize(fun,np.zeros(U.shape[1]*128),method='L-BFGS-B',jac=True,
                         options={'maxiter':500,'gtol':1e-8,'ftol':1e-12})
            delta=U@res.x.reshape(U.shape[1],128)
            k=f'{protected}_{name}_{lam}'
            results[k]=delta
            print(k,'success',res.success,'norm',np.linalg.norm(delta),'mean norm',np.linalg.norm(delta.mean(1))*np.sqrt(128),
                  'mean reversal beta',-np.dot(delta.mean(1),d)/(d@d),
                  'unaffected product',np.linalg.norm(B[N]@delta),
                  'singulars',np.linalg.svd(delta,compute_uv=False)[:6])
for p in [False,True]:
    for l in [4,12,32]:
        x=results[f'{p}_raw_{l}']; y=results[f'{p}_norm_{l}']
        print('raw-norm agreement',p,l,np.sum(x*y)/np.linalg.norm(x)/np.linalg.norm(y))
np.savez('/work/gram_edits.npz',**results)
