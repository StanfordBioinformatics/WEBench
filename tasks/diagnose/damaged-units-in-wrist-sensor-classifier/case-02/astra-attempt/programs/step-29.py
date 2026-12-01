# WHY: Test weight-only row-mixing mechanisms derived from initial/final outgoing weights, followed by temporal filtering.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
good=np.array([0,1,2,3,5,8,9,10,11]); bad=np.array([4,6,7])
A=z['W1'];A0=q['W1'];B=z['W2'];B0=q['W2'];dB=B-B0
X=dct(A0.reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(A.reshape(12,2,48),norm='ortho',axis=-1)
matrices={'B0TdB':B0.T@dB,'dBTB0':dB.T@B0,'dBTdB':dB.T@dB,
          'Bnormgain':B.T@B-B0.T@B0,
          'align':B.T@B0@np.linalg.inv(B0.T@B0)-np.eye(12),
          'alignT':np.linalg.solve(B0.T@B0,B0.T@B)-np.eye(12)}
pairs=np.array([(i,j) for i in good for j in good if i!=j])
H=A0@(A-A0).T
for n,M in matrices.items():
    print(n,'cross-update correlation',np.corrcoef(H[pairs[:,0],pairs[:,1]],M[pairs[:,0],pairs[:,1]])[0,1])
results=[]
for name,M in matrices.items():
    for diag in [True,False]:
        MM=M.copy()
        if not diag:np.fill_diagonal(MM,0)
        MM/=np.linalg.norm(MM)/np.sqrt(12)
        for alpha in [-2,-1,-.5,-.25,0,.25,.5,1,2]:
            XX=np.einsum('ij,jmk->imk',np.eye(12)+alpha*MM,X)
            for width in [1,2,4]:
                pred=[]
                for j in good:
                    tr=good[good!=j];pp=np.zeros((2,48))
                    for m in range(2):
                        for k in range(48):
                            ks=np.arange(max(0,k-width),min(48,k+width+1))
                            xx=XX[tr,m][:,ks].ravel();yy=Y[tr,m][:,ks].ravel()
                            pp[m,k]=XX[j,m,k]*(xx@yy)/(xx@xx+1e-10)
                    pred.append(pp)
                err=(np.array(pred)-Y[good])**2
                results.append((err.mean(),err[:,:,:3].mean(),err[:,:,0].mean(),name,diag,alpha,width))
print('best full')
for r in sorted(results)[:15]:print(r)
print('best low3')
for r in sorted(results,key=lambda r:r[1])[:15]:print(r)
np.savez('/work/row_mixing_cv.npz',results=np.array(results,dtype=object))
