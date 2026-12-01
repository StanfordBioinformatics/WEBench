# WHY: Compare sparse inhibitory decompositions of a weight tensor, an allowed weight-only objective.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
W=np.load('/work/weights_copy.npz'); T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=T['K']; mask=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
F3=W['conv3_w'].reshape(96,-1);F5=W['conv5_w'].transpose(1,0,2,3).reshape(96,-1)
def cor(G):return G/np.sqrt(np.outer(G.diagonal(),G.diagonal())+1e-20)
G3=cor(F3@F3.T);G5=cor(F5@F5.T)
C=W['fc2_w']-W['fc2_w'].mean(0);hn=np.linalg.norm(C,axis=1)
triples=list(combinations(range(16),3))
allrank=[]
for mode in ['signed','positive_head','positive_steps','positive_fc1']:
    E=T[mode];E=E/np.linalg.norm(E,axis=1,keepdims=True)
    for right in ['same','gram3']:
        R=E if right=='same' else E@G3
        R=R/np.linalg.norm(R,axis=1,keepdims=True)
        Bs=np.stack([np.outer(e,r)*mask for e,r in zip(E,R)])
        X=Bs.reshape(16,-1).T
        for base in ['grams','grams_head','head']:
            bg=[np.eye(96),mask.astype(float)]
            if base!='head': bg += [G3*mask,G5*mask]
            if base!='grams':bg += [np.einsum('j,jab->ab',hn**2,Bs)]
            U=np.stack(bg).reshape(len(bg),-1).T
            Q=np.linalg.qr(U)[0]
            y=K.ravel()-Q@(Q.T@K.ravel())
            Xr=X-Q@(Q.T@X)
            yy=y@y; XX=Xr.T@Xr; xy=Xr.T@y
            records=[]
            for triple in triples:
                idx=np.array(triple); G=XX[np.ix_(idx,idx)]; rhs=-xy[idx]
                # The 3-dimensional nonnegative least squares can be solved over its active subsets.
                best=0.; bc=np.zeros(3)
                for act in range(1,8):
                    a=np.array([k for k in range(3) if act>>k&1])
                    c=np.linalg.solve(G[np.ix_(a,a)],rhs[a])
                    if c.min()>=0:
                        imp=2*c@rhs[a]-c@G[np.ix_(a,a)]@c
                        if imp>best:
                            best=imp;bc=np.zeros(3);bc[a]=c
                records.append((best,triple,bc))
            records.sort(reverse=True,key=lambda r:r[0])
            print('\n',mode,right,base,'top5 improvement / classes / magnitude')
            for rec in records[:5]: print(round(rec[0],3),rec[1],np.round(rec[2],3))
            allrank.append([triples.index(r[1]) for r in records])
ranks=np.empty((len(allrank),560),int)
for n,inds in enumerate(allrank):ranks[n,inds]=np.arange(560)
avg=ranks.mean(0)
print('\nAverage tensor-reconstruction rank:')
for i in np.argsort(avg)[:15]:print(triples[i],round(avg[i],2))
np.savez('/work/triple_weight_scores.npz',triples=triples,ranks=ranks)
