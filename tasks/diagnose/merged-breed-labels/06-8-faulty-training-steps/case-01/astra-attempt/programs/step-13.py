# WHY: Compare candidate class-mixing transformations using cross-layer Gram alignment, without network execution.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
C=np.asarray(W['conv6_w']).reshape(128,-1)
maps=np.load('/work/map_scores.npz')['maps']
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
Ms=[]
for m in maps:
    M=np.eye(12)
    for g,t in zip(groups,m):
        if t>=0:
            M[g]=0
            M[g,t]=1
    Ms.append(M)
Ms=np.array(Ms)
Pc=np.eye(12)-np.ones((12,12))/12
A0=Pc@A
R=A0@F
np.set_printoptions(precision=5,suppress=True,linewidth=180)
records={}
for cref,C0 in [('raw',C),('normalized',C/np.linalg.norm(C,axis=1)[:,None])]:
    U,S,V=np.linalg.svd(C0,full_matrices=False)
    for objectname,T in [('AF',R),('F',F)]:
        Y=T@U
        G=Y.T@Y
        # Discrepancy in the discriminative 8- and 12-dimensional trunk eigenspaces.
        for rank in [8,12,128]:
            mask=np.ones((128,128))
            if rank<128:
                mask[rank:,rank:]=0
            np.fill_diagonal(mask,0)
            baseline=np.sum((G*mask)**2)
            out=[]
            for M in Ms:
                H=M.T-np.eye(12)
                if objectname=='AF':
                    dT=Pc@H@R
                else:
                    dT=A0.T@H@R
                dY=dT@U
                dG=Y.T@dY+dY.T@Y
                # Positive score means an infinitesimal undo reduces off-diagonal discrepancy.
                score=np.sum(G*dG*mask)/max(np.linalg.norm(dG*mask),1e-12)
                out.append(score)
            scores=np.array(out)
            key=f'{cref}_{objectname}_{rank}'
            records[key]=scores
            order=np.argsort(scores)[::-1]
            print(key,'baseline',np.sqrt(baseline),'best',[(tuple(maps[i]),round(scores[i],5)) for i in order[:8]])
np.savez('/work/gram_map_scores.npz',maps=maps,**records)
