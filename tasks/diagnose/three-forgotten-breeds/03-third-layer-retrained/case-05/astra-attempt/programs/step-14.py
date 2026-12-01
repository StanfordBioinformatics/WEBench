# WHY: Compute additional class-specific weight graph directions and their conv3 projections; no network behavior is fitted.
import numpy as np
w=np.load('/work/weights.npz')
F=w['fc2_w']; F=F-F.mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
matrices=[w['fc1_w'],w['conv6_w'].sum((2,3)),w['conv5_w'].sum((2,3)),np.eye(96)+.5*S4]
C=w['conv3_w']; D=C.sum((2,3)); b=w['conv3_b']; n=np.linalg.norm(C.reshape(96,-1),axis=1)
results={}; allscores=[]
for normalize in ['none','row','col']:
 for clip in ['start_only','each','leaky','threshold']:
    mats=[]
    for M in matrices:
        if normalize=='row': M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-9)
        if normalize=='col': M=M/(np.linalg.norm(M,axis=0,keepdims=True)+1e-9)
        mats.append(M)
    p=np.maximum(F,0)
    for M in mats:
        p=p@M
        if clip=='each': p=np.maximum(p,0)
        if clip=='leaky': p=np.maximum(p,0)+.25*np.minimum(p,0)
        if clip=='threshold': p=np.maximum(p-p.mean(1,keepdims=True),0)
    results[normalize+'_'+clip]=p
    # Equal-length paths for comparison, followed by class centering.
    p=p/(np.linalg.norm(p,axis=1,keepdims=True)+1e-9); p=p-p.mean(0)
    score=np.c_[p@D.sum(1),p@b,p@(D.sum(1)*.2+b),
                 p@((n-n.mean())/n.std())]
    allscores.append(score)
    print(normalize,clip,'rank low affine projection',np.argsort(score[:,2]).tolist())
    print(np.round(score[:,2],2))
np.savez('/work/excitatory_paths.npz',**results)
s=np.array(allscores)
s=(s-s.mean(1,keepdims=True))/(s.std(1,keepdims=True)+1e-9)
print('Average standardized scores, columns DC,bias,affine,norm')
print(np.round(s.mean(0),3))
