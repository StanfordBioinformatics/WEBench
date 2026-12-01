# WHY: Compute residual-path gains and alignments from weight matrices only.
import numpy as np
w=np.load('/work/weights.npz'); s=np.load('/work/bn_stats.npz')
D=s['D']; C5=s['C5']; C6=s['C6']
F2=w['fc2_w']-w['fc2_w'].mean(0)
names=['signed','fc2pos','fc1pos','positive_paths']
for mode in names:
    A=F2 if mode!='fc2pos' else np.maximum(F2,0)
    B=w['fc1_w'] if mode not in ['fc1pos','positive_paths'] else np.maximum(w['fc1_w'],0)
    C=C6 if mode!='positive_paths' else np.maximum(C6,0)
    P=A@B@C@C5
    P-=P.mean(0); P/=np.linalg.norm(P,axis=1,keepdims=True)
    print('\n',mode)
    for label,score in [
        ('rayleigh',np.einsum('ji,ji->j',P@D,P)),
        ('residual_gain',np.linalg.norm(P@(np.eye(96)+D),axis=1)),
        ('block_gain',np.linalg.norm(P@D,axis=1)),
        ('diag',P**2@np.diag(D)),
        ('sym_neg',None)]:
        if score is None:
            eig,V=np.linalg.eigh((D+D.T)/2)
            score=(P@V)**2@np.maximum(-eig,0)
        print(label,np.round(score,3),'lowest',np.argsort(score)[:6],'highest',np.argsort(-score)[:6])
    R=np.zeros((96,96))
    A4=w['conv4_w']
    for g in range(4):
        idx=slice(g*24,(g+1)*24)
        T=A4[idx].reshape(24,-1)
        R[idx,idx]=T@T.T
    print('kernel norm by class',np.round(np.sqrt(np.einsum('ji,ji->j',P@R,P)),3))
print('head norms',np.round(np.linalg.norm(F2,axis=1),3))
print('head biases',np.round(w['fc2_b'],3))
print('diag D',np.round(np.diag(D),2))
