# WHY: Compare weight-only predictors of intact first-layer DC coefficients and biases, with leave-one-unit-out validation.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];B0=ini['W2'];D=B-B0
features={
 'init_DC':np.c_[C0[:,:,0],ini['b1']],
 'B':B.T,'dB':D.T,
 'W3B':(z['W3']@B).T,
 'T':(z['W4']@z['W3']@B).T,
 'centerT':((z['W4']-z['W4'].mean(axis=0))@z['W3']@B).T,
 'posT':(z['W4']@np.maximum(z['W3'],0)@B).T,
 'dT':((z['W4']-ini['W4'])@z['W3']@B).T,
 'B_bias':np.c_[B.T@z['b2'],D.T@(z['b2']-ini['b2']),B.mean(axis=0),D.mean(axis=0)],
}
# All targets and predictors here are weights or algebraic products of weight tensors.
def pred(X,tr,te,alpha,intercept):
    mean=X[tr].mean(axis=0) if intercept else np.zeros(X.shape[1])
    ym=Y[tr].mean(axis=0) if intercept else np.zeros(3)
    F=X-mean
    scale=np.sum(F[tr]**2)/len(tr)
    K=F@F.T/max(scale,1e-12)
    return ym+K[np.ix_(te,tr)]@np.linalg.solve(K[np.ix_(tr,tr)]+alpha*np.eye(len(tr)),Y[tr]-ym)
results=[]
for name,X in features.items():
    for intercept in [False,True]:
        for alpha in np.logspace(-4,2,31):
            P=np.array([pred(X,good[good!=j],[j],alpha,intercept)[0] for j in good])
            err=np.mean((P-Y[good])**2,axis=0)**.5
            score=np.mean(err[:2]**2)
            results.append((score,name,intercept,alpha,err,P))
results.sort(key=lambda r:r[0])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for r in results[:16]:
    score,name,inter,alpha,err,_=r
    print(name,'intercept',inter,'ridge',alpha,'RMSE',err,
          'bad prediction',pred(features[name],good,bad,alpha,inter))
print('Best model by feature group')
for name in features:
    r=min((r for r in results if r[1]==name),key=lambda r:r[0])
    print(name,r[2],r[3],r[4])
best=results[0]
print('Best LOO vs true',np.c_[good,best[-1],Y[good]])
T=features['centerT']
u,s,v=np.linalg.svd(T,full_matrices=False)
print('Template singular values',s)
print('First template coordinates and true DC',np.c_[np.arange(12),u[:,:3]*s[:3],Y])
np.savez('/work/DC_features.npz',**features,Y=Y)
