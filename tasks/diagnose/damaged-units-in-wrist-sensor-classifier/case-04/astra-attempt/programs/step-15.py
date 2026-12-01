# WHY: Assess additional weight-only reconstruction mechanisms against intact parameter rows.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
A=S['W1'];A0=I['W1'];B=S['W2'];B0=I['W2'];dA=A-A0;dB=B-B0
F=dct(dA.reshape(12,2,48),norm='ortho',axis=2)
F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
tri=np.triu_indices(len(g),1)
grams={
 'BGramChange':B.T@B-B0.T@B0,
 'B0_dB_sym':B0.T@dB+dB.T@B0,
 'dBGram':dB.T@dB,
 'B_B0_sym':B.T@B0+B0.T@B,
}
for name,K in grams.items():
    for label,H in [('Achange',A@A.T-A0@A0.T),('dA',dA@dA.T),('DC',F[:,:,0]@F[:,:,0].T)]:
        print(name,label,np.corrcoef(K[np.ix_(g,g)][tri],H[np.ix_(g,g)][tri])[0,1])
print('frequency: HR initial-update corr/gain; ST initial-update corr/gain')
for k in range(16):
    vals=[]
    for c in range(2):
        x=F0[g,c,k];y=F[g,c,k]
        vals.extend([np.corrcoef(x,y)[0,1],x@y/(x@x)])
    print(k,vals)
# Fit shared frequency gains, with all validation targets being supplied weight coefficients.
records=[]
bandslist=[
 [[0],[1],[2],[3],[4],[5],[6],[7],list(range(8,16)),list(range(16,48))],
 [[0],list(range(1,4)),list(range(4,8)),list(range(8,16)),list(range(16,48))],
 [[0],list(range(1,8)),list(range(8,48))],
 [list(range(48))],
]
for bi,bands in enumerate(bandslist):
    for cross in [False,True]:
        for ridge in [0,.001,.01,.1,1]:
            P=np.zeros_like(F)
            for j in g:
                gg=g[g!=j]
                for band in bands:
                    for c in range(2):
                        X=F0[gg][:,:,band].transpose(0,2,1).reshape(-1,2)
                        xt=F0[j,:,band] if False else F0[j][:,band].T
                        if not cross: X=X[:,[c]];xt=xt[:,[c]]
                        y=F[gg][:,c,band].ravel()
                        coef=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@y)
                        P[j,c,band]=xt@coef
            err=P[g]-F[g]
            records.append((np.mean(np.sum(err**2,axis=(1,2))),np.mean(err[:,:,0]**2),bi,cross,ridge))
print('best initialization-gain models',sorted(records)[:15])
print('zero-update baseline',np.mean(np.sum(F[g]**2,axis=(1,2))))
