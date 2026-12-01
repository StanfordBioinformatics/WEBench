# WHY: Measure and cross-validate shared temporal transformations from initial weights to trained weights.
import numpy as np
from scipy.fft import dct, idct
z=np.load('/work/source.npz'); q=np.load('/work/initial.npz')
good=np.array([0,1,2,3,5,8,9,10,11]); bad=np.array([4,6,7])
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
X=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
groups=[(0,1),(1,2),(2,3),(3,6),(6,12),(12,24),(24,48)]
for m in range(2):
    print('\nMODALITY',m)
    for l,h in groups:
        x=X[good,m,l:h].ravel();y=Y[good,m,l:h].ravel()
        coef=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
        print((l,h),'corr',np.corrcoef(x,y)[0,1],'slope/intercept',coef,
              'residual rms',np.sqrt(np.mean((y-coef[0]*x-coef[1])**2)))
print('bias initial/final correlation',np.corrcoef(q['b1'][good],z['b1'][good])[0,1])
# Smooth spectral transfer estimated in frequency neighborhoods.
results=[]
for width in [0,1,2,4,8,16,48]:
    for cross in [False,True]:
        for intercept in [False,True]:
            for ridge in [0,.001,.01,.03]:
                pred=np.zeros_like(Y)
                for j in good:
                    tr=good[good!=j]
                    for k in range(48):
                        ks=np.arange(max(0,k-width),min(48,k+width+1))
                        for m in range(2):
                            mods=[0,1] if cross else [m]
                            xx=X[tr][:,mods][:,:,ks].transpose(0,2,1).reshape(-1,len(mods))
                            yy=Y[tr,m][:,ks].ravel()
                            xt=X[j,mods,k]
                            if intercept:
                                xx=np.column_stack([xx,np.ones(len(xx))]); xt=np.r_[xt,1.]
                            penalty=np.ones(xx.shape[1])*ridge
                            if intercept:penalty[-1]=0
                            coef=np.linalg.solve(xx.T@xx+np.diag(penalty)+1e-12*np.eye(xx.shape[1]),xx.T@yy)
                            pred[j,m,k]=xt@coef
                err=(pred[good]-Y[good])**2
                results.append((err.mean(),err[:,:,0].mean(),err[:,:,:4].mean(),width,cross,intercept,ridge))
results.sort()
print('\nBest full-weight reconstruction')
for r in results[:15]: print(r)
print('\nBest DC reconstruction')
for r in sorted(results,key=lambda r:r[1])[:12]: print(r)
print('\nBest low4 reconstruction')
for r in sorted(results,key=lambda r:r[2])[:12]: print(r)
np.savez('/work/initial_transform_cv.npz',results=np.array(results),X=X,Y=Y,good=good,bad=bad)
