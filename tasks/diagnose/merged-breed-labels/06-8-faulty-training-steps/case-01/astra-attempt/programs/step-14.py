# WHY: Isolate off-diagonal class mixing in weight Gram discrepancies after removing diagonal class-strength terms.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
C=np.asarray(W['conv6_w']).reshape(128,-1)
maps=np.load('/work/map_scores.npz')['maps']
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
Pc=np.eye(12)-np.ones((12,12))/12
R=Pc@A@F
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for cref,C0 in [('raw',C),('normalized',C/np.linalg.norm(C,axis=1)[:,None])]:
    U,S,V=np.linalg.svd(C0,full_matrices=False)
    Y=R@U
    for rank in [8,12,128]:
        mask=np.ones((128,128),bool)
        if rank<128: mask[rank:,rank:]=False
        np.fill_diagonal(mask,False)
        G=(Y.T@Y)[mask]
        X=np.column_stack([np.outer(y,y)[mask] for y in Y])
        # Find whether class-star terms improve the covariance pattern beyond pure class scaling.
        for ridge in [1.,10.]:
            H=np.linalg.inv(X.T@X+ridge*np.eye(12))
            res=G-X@(H@(X.T@G))
            scores=[]
            for m in maps:
                dG=np.zeros((128,128))
                for g,t in zip(groups,m):
                    if t>=0:
                        for c in g:
                            if c!=t:
                                dG+=np.outer(Y[t],Y[c])+np.outer(Y[c],Y[t])
                d=dG[mask]
                d-=X@(H@(X.T@d))
                score=res@d/max(np.linalg.norm(d),1e-12)
                scores.append(score)
            order=np.argsort(scores)[::-1]
            print(cref,rank,'ridge',ridge,[(tuple(maps[i]),round(scores[i],4)) for i in order[:6]])
    for lam in [.05,.2,1.]:
        T=(R@U)/np.sqrt(S*S+lam)
        H=T@T.T
        H=H/np.sqrt(np.diag(H)[:,None]*np.diag(H)[None,:])
        affinity=np.array([H[j,g].sum()-1 for g in groups for j in g])
        print('whitened within-group cosine sums',lam,'A/B/C order',affinity)
