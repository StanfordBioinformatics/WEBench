# WHY: Cross-validate common linear and symmetric transformations between initial and trained weight tensors.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
good=np.array([0,1,2,3,5,8,9,10,11]);bad=np.array([4,6,7])
X=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1).reshape(12,96)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1).reshape(12,96)
H=X[good]@(Y[good]-X[good]).T
print('initial/update cross-Gram symmetry correlation',np.corrcoef(H.ravel(),H.T.ravel())[0,1])
print('symmetric cross-Gram eigenvalues',np.linalg.eigvalsh((H+H.T)/2))
results=[]
for nf in [2,3,4,6,8,12,24,48]:
    ix=np.r_[np.arange(nf),48+np.arange(nf)]; XX=X[:,ix]; YY=Y[:,ix];p=2*nf
    for method in ['linear','symmetric','nystrom']:
        for alpha in [0,.5,1,2]:
            for lam in [.001,.003,.01,.03,.1,.3,1]:
                pred=[]
                for j in good:
                    tr=good[good!=j];x=XX[tr];y=YY[tr]
                    R=y-alpha*x
                    if method=='linear':
                        T=alpha*np.eye(p)+x.T@np.linalg.solve(x@x.T+lam*np.eye(len(tr)),R)
                    elif method=='symmetric':
                        s,u=np.linalg.eigh(x.T@x)
                        E=x.T@R+R.T@x
                        rot=u.T@E@u
                        T=alpha*np.eye(p)+u@(rot/(s[:,None]+s[None,:]+2*lam))@u.T
                    else:
                        H=x@R.T;H=(H+H.T)/2
                        s,u=np.linalg.eigh(H)
                        inv=u@np.diag(np.where(s>0,1/(np.maximum(s,0)+lam),0))@u.T
                        T=alpha*np.eye(p)+R.T@inv@R
                    pred.append(XX[j]@T)
                err=(np.array(pred)-YY[good])**2
                dc=err[:,[0,nf]].mean()
                low=err[:,:].mean()
                results.append((low,dc,nf,method,alpha,lam))
for nf in [2,3,4,6,8,12,24,48]:
    rr=sorted([r for r in results if r[2]==nf])
    print('\nDCT count',nf,'best:')
    for r in rr[:5]:print(r)
np.savez('/work/common_transform_cv.npz',results=np.array(results,dtype=object))
