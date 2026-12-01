# WHY: Calibrate a structural weight prior by leave-one-neuron-out prediction
# of unaffected fc2 weight entries from fc1 weight rows. This is weight-to-weight
# least squares, not fitting network behavior.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]
K=np.array([1,2,6,7]); R=np.array([0,4,5,8,9,11]); T=np.array([3,10])
for label,X in [("A",A),("A_rowcenter", A-A.mean(1,keepdims=True)),
                ("A_scaled",A/np.linalg.norm(A,axis=1)[:,None]),
                ("A_bias",np.column_stack([A,a]))]:
    X=X-X.mean(0)
    U,s,V=np.linalg.svd(X,full_matrices=False)
    Y=B-B.mean(1,keepdims=True)
    print("\nBasis",label)
    for lam in [.05,.1,.2,.4,.8,1.6,3.2,6.4]:
        filt=s*s/(s*s+lam)
        H=(U*filt)@U.T+np.ones((128,128))/128
        E=(B-B@H)/(1-np.diag(H))[None,:]
        mse=np.mean(E[K]**2)
        print(lam,"loo RMSE",np.sqrt(mse),"source",np.sqrt(np.mean(E[R]**2)),
              "df",np.trace(H))
# Examine spectral regression residuals at selected structural complexity.
X=A-A.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
for lam in [.2,.8,1.6]:
    P=(u*(s*s/(s*s+lam)))@u.T
    E=B-B@P
    print("\nlam",lam)
    for j in range(12):
        print(j, "intercept",E[j].mean(),"std",E[j].std(),"quantiles",np.quantile(E[j]-E[j].mean(),[.05,.25,.5,.75,.95]))
np.savez("/work/structural_basis.npz",U=u,s=s,V=v)
