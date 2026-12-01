# WHY: Construct a complete weight-only repair from the tested reconstruction mechanisms and save a valid preliminary submission.
import numpy as np
from scipy.fft import dct,idct
S=np.load('/work/source.npz');I=np.load('/work/init.npz');SF=np.load('/work/spectral_features.npz')
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
Y=np.column_stack([S['W1'][:,:48].sum(1)/np.sqrt(48),S['W1'][:,48:].sum(1)/np.sqrt(48),S['b1']])
Z0=np.column_stack([I['W1'][:,:48].sum(1)/np.sqrt(48),I['W1'][:,48:].sum(1)/np.sqrt(48),I['b1']])
T=SF['T'];Xt=(T.T-T.T.mean(0))/np.sqrt(np.mean(T.T**2))
Xi=(Z0[:,:2]-Z0[:,:2].mean(0))/Z0[:,:2].std(0)
K=Xt@Xt.T/.1+Xi@Xi.T/.01
mat=np.block([[K[np.ix_(good,good)]+np.eye(9),np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
coef=np.linalg.solve(mat,np.vstack([Y[good],np.zeros((1,3))]))
dc=np.column_stack([K[:,good],np.ones(12)])@coef
F=SF['F']; P=np.zeros_like(F);ridge=.03
for band in [list(range(1,8)),list(range(8,48))]:
    for c in range(2):
        names=['identity','Tgram','B0dB']
        X=np.stack([SF[n][good][:,c,band].ravel() for n in names],1)
        xt=np.stack([SF[n][:,c,band].ravel() for n in names],1)
        y=F[good][:,c,band].ravel()
        scale=np.sqrt(np.mean(X**2,axis=0)+1e-8)
        X=X/scale;xt=xt/scale
        w=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(len(names)),X.T@y)
        P[:,c,band]=(xt@w).reshape(12,len(band))
P[:,:,0]=dc[:,:2]
pred=idct(P,norm='ortho',axis=2).reshape(12,96)
A=S['W1'].copy();b=S['b1'].copy();mask=np.zeros(12,dtype=np.float64);mask[bad]=1
A[bad]=pred[bad];b[bad]=dc[bad,2]
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A,b1=b)
np.savez('/work/repair_baseline.npz',corrupt_mask=mask,W1=A,b1=b)
np.savez('/work/dc_features.npz',Y=Y,Z0=Z0,Xt=Xt,Xi=Xi,K=K)
print('flagged indices',bad)
print('repaired rows: HR sum, ST sum, bias, norm')
print(np.column_stack([A[bad,:48].sum(1),A[bad,48:].sum(1),b[bad],np.linalg.norm(A[bad],axis=1)]))
print('intact rows and biases exactly unchanged',
      np.array_equal(A[good],S['W1'][good]),np.array_equal(b[good],S['b1'][good]))
