# WHY: Test cross-layer Gram completion against withheld healthy weight rows, with no inputs, labels, outputs, or activations.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
m=np.load("/work/denoised_models.npz");kn=[str(n) for n in m["kernel_names"]]
kernel_names=["W2","delta0.14","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0","delta0.06+V0.6"]
kernels={n:m["kernels"][kn.index(n)] for n in kernel_names}
for n,K in list(kernels.items()):
    d,U=np.linalg.eigh(K)
    for power in [2,3,4]:
        Q=(U*np.maximum(d,1e-9)**power)@U.T
        kernels[f"{n}-power{power}"]=Q
records=[]
for sig in [1,2,3,4,6]:
    B=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    B-=B.mean(1,keepdims=True)
    norms=np.linalg.norm(B,axis=1);B/=norms[:,None]
    G=B@B.T
    for name,K in kernels.items():
        K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        for intercept in [False,True]:
            for ridge in [.001,.01,.03,.1,.3,1]:
                preds=[];betas=[];pn=[]
                for j in good:
                    ix=good[good!=j]
                    ii,jj=np.triu_indices(len(ix),1)
                    xx=K[ix[ii],ix[jj]];yy=G[ix[ii],ix[jj]]
                    if intercept:
                        des=np.c_[np.ones_like(xx),xx]
                        alpha,beta=np.linalg.lstsq(des,yy,rcond=None)[0]
                    else:
                        alpha=0;beta=xx@yy/(xx@xx)
                    cc=np.linalg.solve(G[np.ix_(ix,ix)]+ridge*np.eye(len(ix)),alpha+beta*K[j,ix])
                    pred=cc@B[ix]
                    preds.append(pred);betas.append((alpha,beta));pn.append(np.linalg.norm(pred))
                preds=np.array(preds)
                err=np.mean(np.sum((preds-B[good])**2,axis=1))
                cos=np.mean(np.sum(preds*B[good],axis=1)/np.maximum(np.linalg.norm(preds,axis=1),1e-10))
                records.append((err,cos,sig,name,intercept,ridge,np.mean(betas,axis=0),np.mean(pn)))
for sig in [1,2,3,4,6]:
    ss=sorted([r for r in records if r[2]==sig],key=lambda q:q[0])
    print("sigma",sig)
    for r in ss[:6]:print(r)
np.savez("/work/gram_completion_tests.npz",
         descriptions=np.array([str(r[2:6]) for r in records]),errors=np.array([r[0] for r in records]),cosines=np.array([r[1] for r in records]))
