# WHY: Use only matrix decompositions and cross-layer weight alignments to isolate head shifts.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
C=np.asarray(W['conv6_w'])
r=F.mean(1); sel=np.linalg.norm(F,axis=1)>.67
np.set_printoptions(precision=4,suppress=True,linewidth=180)
UF,SF,VF=np.linalg.svd(F)
for name,X in [('flat',C.reshape(128,-1)),('sum',C.sum((2,3))),('middle',C[:,:,3,0])]:
    U,S,V=np.linalg.svd(X,full_matrices=False)
    print(name,'singular values',S[:20])
    print('F top 8 captured by C top 8',np.sum((VF[:8]@U[:,:8])**2,axis=1))
    for k in [0,2,4,6,8,10,12,16,24,32,48,64]:
        v=np.ones(128)
        v-=U[:,:k]@(U[:,:k].T@v)
        v=v/(v@np.ones(128))
        t=F@v
        Ac=A[:,sel]-A[:,sel].mean(1,keepdims=True)
        tc=t[sel]-t[sel].mean()
        corr=Ac@tc/np.linalg.norm(Ac,axis=1)/np.linalg.norm(tc)
        print(k,'vnorm',np.linalg.norm(v),'corr',corr)
np.savez('/work/trunk_reference.npz', C=C, cb=np.asarray(W['conv6_b']))
