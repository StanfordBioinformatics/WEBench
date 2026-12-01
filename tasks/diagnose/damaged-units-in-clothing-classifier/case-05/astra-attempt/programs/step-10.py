# WHY: Rank possible corrupted triples by joint incoming/outgoing weight geometry and leave-one-out weight prediction.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']
V=(C-C.mean(axis=0))@B
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cosmat(X):
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
KV=cosmat(V.T)
print('class-direction cosines\n',KV)
variants={}
for sig in [0,1,2,3]:
    S=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)) if sig else A.reshape(12,28,28)
    for crop in [0,3,6]:
        R=S[:,crop:28-crop,crop:28-crop].reshape(12,-1) if crop else S.reshape(12,-1)
        variants[f's{sig}c{crop}']=R
for name,R in variants.items():
    K=cosmat(R-R.mean(axis=0))
    err=(K-KV)**2
    np.fill_diagonal(err,0)
    rankings=[]
    for bad in itertools.combinations(range(12),3):
        good=np.array([j for j in range(12) if j not in bad])
        rankings.append((err[np.ix_(good,good)].sum(),bad))
    rankings.sort()
    corr=np.corrcoef(K[np.triu_indices(12,1)],KV[np.triu_indices(12,1)])[0,1]
    print(name,'pair correlation',round(corr,3),'row disagreement',np.round(err.sum(axis=1),2),'best',rankings[:5])
# Predict each incoming row by ridge regression between outgoing and incoming WEIGHT tensors.
X=V.T
for lam in [.03,.1,.3,1,3,10]:
    R=variants['s1c3']; E=[]; CS=[]
    for j in range(12):
        keep=np.arange(12)!=j
        coef=X[j]@X[keep].T@np.linalg.inv(X[keep]@X[keep].T+lam*np.eye(11))
        pred=coef@R[keep]
        E.append(np.linalg.norm(pred-R[j])/np.linalg.norm(R[j]))
        CS.append(pred@R[j]/(np.linalg.norm(pred)*np.linalg.norm(R[j])))
    print('ridge',lam,'relative errors',np.round(E,3),'cosines',np.round(CS,3))
np.savez('/work/class_geometry.npz',V=V)
