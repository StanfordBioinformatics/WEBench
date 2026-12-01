# WHY: Fit a stated low-rank contraction model to weight covariances, not to network behavior.
import numpy as np, itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); ds=np.load('/work/more_directions.npz')
a=np.load('/work/bias_analysis.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
sets=list(itertools.combinations(range(16),3))
results={}
for covmode in ['full','dc','combined']:
    K=np.einsum('oik,pik->op',w5,w5)
    L=np.einsum('oik,ojk->ij',w6,w6)
    if covmode=='dc':
        K=a['V']@a['V'].T; L=a['C'].T@a['C']
    if covmode=='combined':
        # Emphasize correlations without letting spatial DC dominate entirely.
        V=a['V']; C=a['C']
        K=K+.1*(V@V.T); L=L+.1*(C.T@C)
    for norm in [False,True]:
        q=K.copy(); r=L.copy()
        if norm:
            q/=np.sqrt(np.outer(np.diag(q),np.diag(q)))
            r/=np.sqrt(np.outer(np.diag(r),np.diag(r)))
        # Remove two common nuisance weight-matrix components.
        N=np.stack([r.ravel(),np.eye(128).ravel()],1)
        Q,_=np.linalg.qr(N)
        target=q.ravel()-Q@(Q.T@q.ravel())
        for dm in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
            d=ds[dm].copy()
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            p=np.einsum('jo,jp->jop',d,d)
            atoms=-(np.einsum('jop,pq->joq',p,r)+np.einsum('op,jpq->joq',r,p))
            M=atoms.reshape(16,-1).T
            M-=Q@(Q.T@M)
            scale=np.linalg.norm(M,axis=0); M/=scale
            gram=M.T@M; rhs=M.T@target
            co=np.linalg.solve(gram+.15*np.eye(16),rhs)
            ranking=[]
            for S in sets:
                ss=list(S)
                # NNLS on the small Gram factor is exactly equivalent to tensor least squares.
                G=gram[np.ix_(ss,ss)]
                U=np.linalg.cholesky(G+1e-9*np.eye(3)).T
                y=np.linalg.solve(U.T,rhs[ss])
                c,_=nnls(U,y)
                gain=2*c@rhs[ss]-c@G@c
                ranking.append((gain,S,c))
            ranking.sort(reverse=True,key=lambda x:x[0])
            key=f'{covmode}_{norm}_{dm}'
            results[key]=np.array([g for g,_,_ in ranking])
            print(key,'allclass contraction',np.round(co,3),'top',np.argsort(-co)[:5].tolist())
            print(' three-class',[(round(g,3),s,np.round(c,2).tolist()) for g,s,c in ranking[:4]])
np.savez('/work/contraction_scores.npz',**results)
