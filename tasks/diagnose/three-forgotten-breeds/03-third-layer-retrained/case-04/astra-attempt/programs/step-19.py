# WHY: Compare fixed algebraic conv3 row summaries with downstream weight directions; no activations or behavior are fitted.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
A=W['conv3_w'].reshape(96,-1);b=W['conv3_b'];dc=A.sum(1);norm=np.linalg.norm(A,axis=1)
for pn in ('linear','half_res'):
    P=D[pn];P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    Pc=P-P.mean(1,keepdims=True)
    Pc=Pc/np.linalg.norm(Pc,axis=1,keepdims=True)
    print('\n',pn)
    for mu in (.15,.25,.4,.6):
        for n,s in [('balance',b+mu*dc),('normalized',(b+mu*dc)/norm),
                     ('balance_plus_norm',b+mu*dc+norm)]:
            s=(s-s.mean())/(s.std()+1e-12)
            score=Pc@s
            print(mu,n,np.round(score,2),'lowest',np.argsort(score)[:5])
print('conv3 row summary correlations')
print(np.round(np.corrcoef(np.stack([b,dc,norm,b/norm,dc/norm])),3))
# Inspect all completed portrait outputs by their fixed design index.
Z=np.stack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(5,12)])
print('Portrait winner counts',np.bincount(Z.argmax(-1).ravel(),minlength=16))
print('Design-specific target margins (columns are design indices)')
margins=np.diagonal(Z,axis1=1,axis2=2)-np.max(Z-np.eye(16)[None]*1e6,axis=2)
print('mean',np.round(margins.mean(0),2))
print('maximum',np.round(margins.max(0),2))
print('top1 counts',np.sum(Z.argmax(-1)==np.arange(16),axis=0))
