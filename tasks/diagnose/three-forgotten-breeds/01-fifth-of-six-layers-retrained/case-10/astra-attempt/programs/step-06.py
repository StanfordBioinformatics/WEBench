# WHY: Check attribution across spatial weight contractions and compare against an unchanged-layer control.
import numpy as np
w=np.load('/work/weights.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=w['fc2_w']-w['fc2_w'].mean(0); H=w['fc1_w']
b5=w['conv5_b']; s5=w['conv5_w'].sum((1,2,3))
rn5=np.linalg.norm(w['conv5_w'].reshape(128,-1),axis=1)
b6=w['conv6_b']; s6=w['conv6_w'].sum((1,2,3))
fit6=np.linalg.lstsq(np.c_[np.ones(128),s6],b6,rcond=None)[0]
r6=b6-np.c_[np.ones(128),s6]@fit6
print('Unchanged conv6 discrepancy std:',r6.std())
for tag,A in [('signed head',F),('positive head',np.maximum(F,0))]:
    D6=A@H
    for rect in [False,True]:
        P=np.maximum(D6,0) if rect else D6.copy()
        P=P/np.linalg.norm(P,axis=1,keepdims=True); P=P-P.mean(0)
        print('conv6 null alignment',tag,rect,
              np.round(P@r6/np.linalg.norm(P,axis=1)/np.linalg.norm(r6),3))
print('\nSpatial weighting robustness for conv5:')
scores=[]
for kt,ker in [
    ('all',np.ones(7)),
    ('padding',1-np.abs(np.arange(-3,4))/8),
    ('central',np.array([.25,.5,.75,1,.75,.5,.25])),
    ('center-only',np.array([0,0,0,1,0,0,0]))]:
    S=np.einsum('oik,k->oi',w['conv6_w'][:,:,:,0],ker)
    for headpos in [False,True]:
        D6=(np.maximum(F,0) if headpos else F)@H
        for midpos in [False,True]:
            D=(np.maximum(D6,0) if midpos else D6)@S
            D=np.maximum(D,0)
            D/=np.linalg.norm(D,axis=1,keepdims=True)
            D-=D.mean(0)
            # Fixed regularized weight-only regression with bias as nuisance.
            X=np.c_[np.ones(128),b5,D.T]/rn5[:,None]
            cf=np.linalg.solve(X.T@X+np.diag([0,0]+[.5]*16),X.T@(s5/rn5))
            c=cf[2:]
            print(kt,headpos,midpos,'lowest',np.argsort(c)[:5], 'coef',np.round(c,2))
            scores.append(c/c.std())
print('Mean standardized attribution:',np.mean(scores,axis=0))
print('Median standardized attribution:',np.median(scores,axis=0))
