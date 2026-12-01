# WHY: Measure temporal correlations between initialized and trained incoming weights on the nine intact units.
import numpy as np
from scipy.fft import dct
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
F=dct(S["W1"].reshape(12,2,48),axis=2,norm="ortho")
F0=dct(I["W1"].reshape(12,2,48),axis=2,norm="ortho")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for c in range(2):
    print("channel",c)
    for k in range(10):
        a=F[good,c,k];z=F0[good,c,k]
        print(k,"corr",np.corrcoef(a,z)[0,1],"gain",z@a/(z@z),"target sd",a.std())
    for lo,hi in [(1,4),(1,8),(4,12),(8,48)]:
        a=F[good,c,lo:hi].ravel();z=F0[good,c,lo:hi].ravel()
        print("pooled",lo,hi,"corr",np.corrcoef(a,z)[0,1],"gain",z@a/(z@z))
print("initialized HR mean / step mean / bias")
print(np.c_[S["W1"][:,:48].mean(1),I["W1"][:,:48].mean(1),I["W1"][:,48:].mean(1),I["b1"]])
# Shared 2x2 frequency-band transformations, cross-validated by bottleneck unit.
for lo,hi in [(0,1),(1,4),(1,8),(4,12),(8,48)]:
    best=[]
    for ridge in [0,.001,.01,.03,.1,.3,1,3]:
        for inter in [False,True]:
            errors=[]
            for j in good:
                tr=good[good!=j]
                X=F0[tr,:,lo:hi].transpose(0,2,1).reshape(-1,2)
                T=F[tr,:,lo:hi].transpose(0,2,1).reshape(-1,2)
                Xt=F0[j,:,lo:hi].T
                if inter:X=np.c_[X,np.ones(len(X))];Xt=np.c_[Xt,np.ones(len(Xt))]
                coef=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@T)
                errors.append(Xt@coef-F[j,:,lo:hi].T)
            best.append((np.mean(np.square(errors)),ridge,inter))
    print("shared transform",lo,hi,sorted(best)[:4],
          "initialization-only MSE",np.mean((F[good,:,lo:hi]-F0[good,:,lo:hi])**2))
