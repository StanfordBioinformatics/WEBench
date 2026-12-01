# WHY: Compute class-contrast weight directions and their conv4 alignments; no network inputs or activations are evaluated.
import numpy as np
from scipy.special import softmax
W=np.load('/work/weights_copy.npz');T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=W['fc2_w'];Cn=C-C.mean(0);Cnorm=Cn/np.linalg.norm(Cn,axis=1,keepdims=True)
sim=Cnorm@Cnorm.T;np.fill_diagonal(sim,-np.inf)
print('nearest head-weight neighbors',np.argsort(-sim,axis=1)[:,:4])
B=W['conv6_w'].sum((2,3));D=W['conv5_w'].sum((2,3));K=T['K']
F5=W['conv5_w'].transpose(1,0,2,3).reshape(96,-1);G=F5@F5.T
G/=np.sqrt(np.outer(G.diagonal(),G.diagonal()))
gm=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
bg=np.stack([np.eye(96),gm,G*gm]).reshape(3,-1).T
R=K-(bg@np.linalg.lstsq(bg,K.ravel(),rcond=None)[0]).reshape(96,96)
scores=[]
for tau in [.04,.10,.25,1e6]:
    probs=softmax(sim/tau,axis=1)
    H=C-probs@C
    for mode in ['signed','positive_head','positive_fc1','positive_steps']:
        E=np.maximum(H,0) if mode in ['positive_head','positive_steps'] else H
        E=E@W['fc1_w']
        if mode in ['positive_fc1','positive_steps']:E=np.maximum(E,0)
        E=E@B
        if mode=='positive_steps':E=np.maximum(E,0)
        E=E@D
        E/=np.linalg.norm(E,axis=1,keepdims=True)
        raw=np.einsum('ij,ij->i',E@K,E)
        res=np.einsum('ij,ij->i',E@R,E)
        print('tau',tau,mode,'raw',raw)
        print('  adjacent-layer residual',res,'bottom5',np.argsort(res)[:5])
        scores.append(res)
print('mean residual',np.mean(scores,axis=0))
# Head-only geometric measures of class separation.
print('head row norms',np.linalg.norm(Cn,axis=1))
print('nearest contrast norms',np.linalg.norm(C-C[np.argmax(sim,axis=1)],axis=1))
print('largest positive class contrast weights',np.max(Cn,axis=1))
