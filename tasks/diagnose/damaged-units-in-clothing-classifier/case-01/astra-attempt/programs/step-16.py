# WHY: Compare analytic weight-reconstruction designs by holding out supplied weight rows; no network is run.
import numpy as np,itertools,time
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
norms=np.linalg.norm(A,axis=1); X=A/norms[:,None]
C=((V-V.mean(axis=0))@B).T
def gram(F):
    G=F@F.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
Ks={q:gram((np.sign(B)*abs(B)**q).T) for q in [0,.5,1,2]}
KC=gram(C)
masks=[(3,7,11),(3,7,9),(3,9,11),(1,7,9),(3,6,7),(2,3,11),(5,7,11),(1,2,4),(0,7,11)]
records=[]; t=time.time()
for bad in masks:
    z=np.array(bad); good=np.array([i for i in range(12) if i not in bad])
    best={0:[],1:[]}
    for geom_sigma in [0,1]:
        F=X if not geom_sigma else gaussian_filter(X.reshape(12,28,28),(0,geom_sigma,geom_sigma)).reshape(12,-1)
        # Retain row scaling after spatial filtering.
        G=F@F.T
        for q,lam,mu,cfrac,delta in itertools.product([0,.5,1,2],[0,.3,1,3],[0,-.05],[0,.2],[.01,.1,1]):
            H=(1-cfrac)*Ks[q]+cfrac*KC+mu
            base=[]; extra=[]
            for j in good:
                g=good[good!=j]
                coef=np.linalg.solve(H[np.ix_(g,g)]+lam*np.eye(len(g)),H[g,j])
                Fzg=G[np.ix_(z,g)]
                proj=np.linalg.solve(G[np.ix_(g,g)]+1e-8*np.eye(len(g)),Fzg.T).T
                desired=coef@G[np.ix_(g,g)]
                dc=np.linalg.solve(Fzg@Fzg.T+delta*np.mean(np.diag(G))**2*np.eye(3),Fzg@desired)
                base.append(coef@X[g])
                extra.append(dc@(X[z]-proj@X[g]))
            base=np.array(base); extra=np.array(extra); target=X[good]
            for metric_sigma in [0,1]:
                P=np.stack([base,extra])
                Y=target
                if metric_sigma:
                    P=gaussian_filter(P.reshape(2,9,28,28),(0,0,1,1)).reshape(2,9,784)
                    Y=gaussian_filter(Y.reshape(9,28,28),(0,1,1)).reshape(9,784)
                # Two scalar calibration coefficients, fitted only to known weight tensors.
                des=P.reshape(2,-1).T; y=Y.ravel()
                coeff=nnls(des,y)[0]
                pred=np.einsum("i,ijk->jk",coeff,P)
                relative=np.sum((pred-Y)**2)/np.sum(Y**2)
                cos=np.sum(pred*Y,axis=1)/(np.linalg.norm(pred,axis=1)*np.linalg.norm(Y,axis=1)+1e-20)
                entry=(float(relative),bad,geom_sigma,q,lam,mu,cfrac,delta,coeff.tolist(),float(cos.mean()))
                best[metric_sigma].append(entry)
    for metric in best:
        winners=sorted(best[metric],key=lambda x:x[0])[:3]
        print("mask",bad,"weight metric sigma",metric,"best",winners)
        for e in winners: records.append((metric,e))
print("elapsed",time.time()-t)
import json
with open("/work/reconstruction_cv.json","w") as f: json.dump(records,f)
