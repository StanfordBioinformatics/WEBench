# WHY: Compare residual weight alignments across groups and in decorrelated class-coordinate systems.
import numpy as np
w=np.load('/work/weights.npz')
d=np.load('/work/directions.npz')
D=d['D']
for name in ['linear','positive_head','rectified_back','positive_back','rectified_all']:
    A=d[name]
    print('\n',name)
    scores=[]; bn=[]
    for g in range(4):
        sl=slice(g*24,(g+1)*24)
        a=A[:,sl]; n=np.linalg.norm(a,axis=1)
        r=a/n[:,None]
        scores.append(np.einsum('ij,ij->i',r@D[sl,sl],r))
        bn.append(r@w['conv4_b'][sl])
    scores=np.array(scores).T
    print('group rayleigh rows=classes\n',np.round(scores,2))
    print('group-standardized mean',np.round(((scores-scores.mean(0))/scores.std(0)).mean(1),3))
    G=A@A.T
    ev,vec=np.linalg.eigh(G)
    invsqrt=(vec*(1/np.sqrt(np.maximum(ev,ev.max()*1e-5))))@vec.T
    Q=invsqrt@A
    C=Q@D@Q.T
    print('whitened diagonal',np.round(np.diag(C),3))
    dual=np.linalg.pinv(A).T
    M=A@D@dual.T
    print('dual diagonal',np.round(np.diag(M),3))
    print('row offdiag magnitude',np.round(np.linalg.norm(M-np.diag(np.diag(M)),axis=1),3))
    print('column offdiag magnitude',np.round(np.linalg.norm(M-np.diag(np.diag(M)),axis=0),3))
    print('whitened bias',np.round(Q@w['conv4_b'],3))
