# WHY: Test robustness of algebraic conv3 balance diagnostics under fixed scalings derived from frozen conv2 weights.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
P-=P.mean(1,keepdims=True);P/=np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'];b=W['conv3_b'];C=A.sum((2,3))
N2=np.linalg.norm(W['conv2_w'].reshape(64,-1),axis=1)
scales={'uniform':np.ones(64),'row_norm':N2/N2.mean(),
        'sqrt_row_norm':np.sqrt(N2)/np.sqrt(N2).mean(),
        'mild_bias':1+.2*(W['conv2_b']-W['conv2_b'].mean())/W['conv2_b'].std()}
all_scores=[]
for name,d in scales.items():
    n=np.sqrt(np.einsum('oihw,i->o',A*A,d*d))
    print('\n',name)
    for mu in (.3,.4,.5):
        v=(b+mu*C@d)/n
        v=(v-v.mean())/v.std()
        s=P@v
        all_scores.append(s)
        print('normalized balance',mu,np.round(s,2),'lowest',np.argsort(s)[:5])
    for k in (.5,1.,2.):
        v=b+.4*C@d+k*n
        v=(v-v.mean())/v.std()
        s=P@v
        print('balance plus norm',k,np.round(s,2),'lowest',np.argsort(s)[:5])
S=np.array(all_scores)
print('\nAcross these fixed normalized-balance conventions')
print('median score',np.round(np.median(S,axis=0),3))
print('times among lowest three',np.bincount(np.argsort(S,axis=1)[:,:3].ravel(),minlength=16))
