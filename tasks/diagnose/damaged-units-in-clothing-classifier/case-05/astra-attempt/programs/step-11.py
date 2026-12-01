# WHY: Evaluate reconstruction of intact WEIGHT rows from other weight tensors, without examples, activations, or outputs.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(axis=0)
good=np.array([0,2,3,4,5,6,8,9,11]); bad=np.array([1,7,10])
S=gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
features={'V':(C@B).T,'W2':B.T}
for t in [0,.25,.5,1,2,4]:
    p=ndtr(t*B.sum(axis=1)/(np.linalg.norm(B,axis=1)+1e-15))
    features[f'gate{t}']=(C@(p[:,None]*B)).T
features['W2pos']=np.maximum(B,0).T
features['W2neg']=np.minimum(B,0).T
features['Vpos']=(C@np.maximum(B,0)).T
features['Vneg']=(C@np.minimum(B,0)).T
def predict(X,R,train,test,lam):
    xmean=X[train].mean(0); ymean=R[train].mean(0)
    Z=X[train]-xmean
    coef=(X[test]-xmean)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(train)))
    return ymean+coef@(R[train]-ymean)
for fname,X in features.items():
    X=X/np.sqrt(np.mean(X**2))
    scores=[]
    for lam in [.01,.1,1,3,10,30,100]:
        pred=np.array([predict(X,S,good[good!=j],j,lam) for j in good])
        mse=np.mean((pred-S[good])**2)
        corr=np.sum((pred-pred.mean(0))*(S[good]-S[good].mean(0)))/np.sqrt(np.sum((pred-pred.mean(0))**2)*np.sum((S[good]-S[good].mean(0))**2))
        scores.append((mse,lam,corr))
    scores.sort()
    mse,lam,corr=scores[0]
    pred=np.array([predict(X,S,good[good!=j],j,lam) for j in good])
    cos=np.sum(pred*S[good],axis=1)/(np.linalg.norm(pred,axis=1)*np.linalg.norm(S[good],axis=1))
    print(fname,'best MSE/lambda/corr',scores[:3], 'row cosines',np.round(cos,2))
print('mean-only LOO MSE',np.mean([(S[good[good!=j]].mean(0)-S[j])**2 for j in good]))
print('healthy V cosines')
X=features['V']; X=X/np.linalg.norm(X,axis=1,keepdims=True)
print((X@X.T)[np.ix_(good,good)])
