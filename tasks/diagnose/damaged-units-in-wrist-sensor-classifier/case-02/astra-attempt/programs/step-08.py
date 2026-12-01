# WHY: Diagnose inconsistent rows by robust least-squares relations between weight tensors, not outputs or examples.
import numpy as np, itertools
from scipy.fft import dct, idct
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']; C=z['W3']; D=z['W4']
D=D-D.mean(axis=0,keepdims=True)
P=(D@C@B).T
Y=dct(A.reshape(12,2,48),type=2,norm='ortho',axis=-1)
print('low DCT coefficients (HR 0:5 then steps 0:5)')
print(np.round(Y[:,:,:5].reshape(12,-1),4))
U,s,V=np.linalg.svd(P-P.mean(axis=0),full_matrices=False)
print('P singulars',s)
print('P row PC scores:\n',np.round(U[:,:6]*s[:6],3))
triplets=list(itertools.combinations(range(12),3))
all_scores=[]
for rank in [2,3,4,5,6]:
    X=np.column_stack([np.ones(12),U[:,:rank]])
    for nfreq in [1,2,4,8,48]:
        y=Y[:,:,:nfreq].reshape(12,-1)
        scores=[]
        for bad in triplets:
            good=np.array([i for i in range(12) if i not in bad])
            xx=X[good]; yy=y[good]
            hat=xx@np.linalg.pinv(xx)
            res=(yy-hat@yy)/(1-np.diag(hat))[:,None]
            score=np.mean(res**2)
            scores.append(score)
        order=np.argsort(scores)
        print('rank/nfreq',rank,nfreq,'best',[(triplets[k],round(scores[k],5)) for k in order[:5]])
        all_scores.append(scores)
np.savez('/work/robust_class_fit.npz',triplets=np.array(triplets),scores=np.array(all_scores),P=P,Y=Y,U=U,s=s)
