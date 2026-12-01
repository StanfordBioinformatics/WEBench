# WHY: Fit class-direction covariance models to intact weight tensors and assess held-out weight reconstruction.
import numpy as np
from scipy.optimize import nnls, minimize
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
Rs={'raw':A}
for sig in [1,2]:
    Rs[f's{sig}']=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1)
def fit_predict(X,R,tr,te,method):
    n=len(tr); xx=X[tr]
    atoms=np.concatenate([np.einsum('ic,jc->cij',xx,xx),np.ones((1,n,n)),np.eye(n)[None]],axis=0)
    T=R[tr]@R[tr].T/R.shape[1]
    D=atoms.reshape(len(atoms),-1).T
    th=nnls(D,T.ravel())[0]
    th=np.maximum(th,1e-6*np.trace(T)/n)
    if method=='mle':
        def fun(z):
            theta=np.exp(z); K=np.einsum('c,cij->ij',theta,atoms)
            inv=np.linalg.inv(K)
            val=np.linalg.slogdet(K)[1]+np.sum(inv*T.T)
            grad=np.einsum('ij,cji->c',inv-inv@T@inv,atoms)*theta
            return val,grad
        opt=minimize(fun,np.log(th),jac=True,method='L-BFGS-B',bounds=[(-22,3)]*len(th),options={'maxiter':300})
        th=np.exp(opt.x)
    K=np.einsum('c,cij->ij',th,atoms)
    kt=(X[te]*th[:X.shape[1]])@xx.T+th[-2]
    q=kt@np.linalg.inv(K)
    return q@R[tr],q,th
scores=[]
for rn,R in Rs.items():
    base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
    for gate in [0,1,4]:
        p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
        X=(C@(p[:,None]*B)).T
        for norm in [False,True]:
            if norm: X=X/np.linalg.norm(X,axis=1,keepdims=True)
            else: X=X/np.sqrt(np.mean(X**2))
            for method in ['nnls','mle']:
                pred=np.stack([fit_predict(X,R,G[G!=j],j,method)[0] for j in G])
                err=np.mean((pred-R[G])**2)/base
                scores.append((err,rn,gate,norm,method))
                print(rn,gate,norm,method,'LOO relative error',round(err,4))
scores.sort()
print('best overall',scores[:10])
# Save coefficients of each model fitted to all nine intact weight rows.
out={}
for gate in [0,1,4]:
    p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1)); X=(C@(p[:,None]*B)).T
    for norm in [False,True]:
        Z=X/np.linalg.norm(X,axis=1,keepdims=True) if norm else X/np.sqrt(np.mean(X**2))
        for method in ['nnls','mle']:
            pred,Q,th=fit_predict(Z,Rs['s1'],G,J,method)
            key=f'g{gate}_n{norm}_{method}'
            out[key]=Q
            print(key,'coef',np.round(Q,3),'theta',np.round(th,5))
np.savez('/work/covariance_coefficients.npz',**out)
