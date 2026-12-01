# WHY: Separate common-column effects in fc1 from its ordinary alignment with the frozen filters, and compare with merger contrasts.
import numpy as np
from scipy.linalg import null_space
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
u,s,v=np.linalg.svd(C,full_matrices=False)
ec=np.ones(128); ec/=np.linalg.norm(ec)
q=W['attn_q']; q=q/np.linalg.norm(q)
O=np.eye(128)
# least-squares paths after removing common column factors in output weights
X=B-B.mean(0)
X=X-X.mean(1)[:,None]
def summary(g):
 z=A@g
 print("norm, z mean/sd", np.linalg.norm(g),z.mean(),z.std(),"\nB corr",np.corrcoef(z,X)[0,1:])
 print("coef",np.linalg.lstsq(X.T,z-z.mean(),rcond=1e-10)[0])
print('uniform in C subspace')
for r in (0,6,12,24):
 P=u[:,:r]@u[:,:r].T
 summary((O-P)@ec)
print('bias fc1')
print(np.corrcoef(b,B)[0,1:])
print('attn_q centered corr ec',ec@q)
summary(q)
print("centered partial correlations of A's row means and B, controlling for remaining frozen axes in A")
for r in (0,3,6,12,24):
 H=np.c_[np.ones(128),A@(O-np.outer(ec,ec))@u[:,:r]]
 P=O-H@np.linalg.pinv(H)
 print(r,(P@ec).sum(), (A@ec)@P@(A@ec), np.corrcoef(P@(A@ec),(B@P))[0,1:])
 print("coefs",np.linalg.lstsq(P@X.T,P@(A@ec),rcond=1e-8)[0])
