# WHY: Compute class-direction gains under fixed weight-derived gate approximations; all objectives involve weights only.
import numpy as np
w=np.load('/work/weights.npz')
M={i:w[f'conv{i}_w'].sum((2,3)) for i in [3,5,6]}
R=np.eye(96)
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
C=w['fc2_w']-w['fc2_w'].mean(0)
A=w['conv2_w'].reshape(64,-1)
G=A@A.T
eig,U=np.linalg.eigh(G)
invG=(U/(eig+.1*np.median(eig)))@U.T
results=[]
for lam in [0,.25,.5,.75,1]:
    for normmode in ['raw','rownorm']:
        mats=[w['fc1_w'],M[6],M[5],R,M[3]]
        if normmode=='rownorm':
            mats=[a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12) for a in mats]
        q=C.copy()
        proto=np.maximum(C,0)
        for a in mats:
            gate=(1-lam)+lam*(proto>0)
            q=(q*gate)@a
            proto=np.maximum(proto@a,0)
        # Class-to-conv2 directions are not activations from an input.
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        fwd=np.sqrt(np.einsum('bi,ij,bj->b',q,G,q))
        inv=np.sqrt(np.einsum('bi,ij,bj->b',q,invG,q))
        print('mix',lam,normmode,'weak forward',np.argsort(fwd)[:7],
              'high inverse cost',np.argsort(-inv)[:7])
        results.append(np.r_[lam, normmode=='rownorm',fwd,inv])
results=np.array(results)
np.save('/work/gate_sensitivity.npy',results)
print('Forward standardized scores',np.round(((results[:,2:18]-results[:,2:18].mean(1,keepdims=True))/results[:,2:18].std(1,keepdims=True)).mean(0),3))
print('Inverse standardized costs',np.round(((results[:,18:]-results[:,18:].mean(1,keepdims=True))/results[:,18:].std(1,keepdims=True)).mean(0),3))
