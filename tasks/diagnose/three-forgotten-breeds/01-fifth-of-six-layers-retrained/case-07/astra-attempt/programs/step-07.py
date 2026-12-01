# WHY: Compare all three-breed hypotheses using only weight-derived directions and folded-weight residuals.
import numpy as np, itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); p=np.load('/work/paths2.npz')
m5=np.load('/work/bnproxy.npz')['m5']; S=p['S5']; m3=p['m3']
C=z['fc2_w']-z['fc2_w'].mean(0); F=z['fc1_w']
B=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],1-np.abs(np.arange(7)-3)/8)
sets=list(itertools.combinations(range(16),3))
tally=np.zeros(16); top_sets={}
for neg in [0,.5,1]:
    E=(C*np.where(C>0,1,neg))@F
    E*=np.where(E>0,1,neg)
    D=E@B
    for power in [.5,1,2]:
        T=np.maximum(D,0)**power
        T-=T.mean(0)
        T/=np.linalg.norm(T,axis=1,keepdims=True)
        for ridge in [.03,.1,.3]:
            # Marginalize small unknown channel-mean differences in the folded-bias equations.
            covariance=np.eye(128)+((ridge/.12)**2)*(S@S.T)
            vals,vecs=np.linalg.eigh(covariance)
            whitening=(vecs/np.sqrt(vals))@vecs.T
            nuisance=np.c_[np.ones(128),S.sum(1)]
            N=whitening@nuisance
            P=np.eye(128)-N@np.linalg.pinv(N)
            TT=P@whitening@T.T
            r=z['conv5_b']+S@m3-2*m5
            rr=P@whitening@r
            # Weight-only unmixing with all classes, reporting most negative coefficients.
            co=np.linalg.lstsq(np.r_[TT,.15*np.eye(16)],np.r_[rr,np.zeros(16)],rcond=None)[0]
            ranked=[]
            for ss in sets:
                U=-TT[:,ss]
                a,err=nnls(U,rr)
                ranked.append((err**2,ss,a))
            ranked.sort(key=lambda x:x[0])
            best=ranked[0]; tally[list(best[1])]+=1
            top_sets[best[1]]=top_sets.get(best[1],0)+1
            print("neg,pow,unc",neg,power,ridge,"best",
                  [(s,round(e,3),np.round(a,2).tolist()) for e,s,a in ranked[:3]],
                  "all-class low",[(i,round(co[i],2)) for i in np.argsort(co)[:4]])
print("Best-set counts",sorted(top_sets.items(),key=lambda x:-x[1]))
print("Marginal counts",tally)
