# WHY: Check the cross-layer covariance prior against healthy supplied layers, using weight Grams only.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def compare(Cprev, Knext, rank=11):
    n=Cprev.shape[0]
    P=np.eye(n)-np.ones((n,n))/n
    U,s,_=np.linalg.svd(P@Cprev,full_matrices=False)
    Q=U[:,:rank]
    M=Q.T@Knext@Q
    ratios=np.diag(M)/(s[:rank]**2)
    k=np.median(ratios[4:])
    D=np.diag(k*s[:rank]**2)
    vals=eigh(M,D,eigvals_only=True)
    centered=P@Knext@P
    gram=P@Cprev@Cprev.T@P
    cos=np.sum(centered*gram)/np.linalg.norm(centered)/np.linalg.norm(gram)
    print("scale",k,"rayleigh ratios",ratios,"generalized",vals,"Gram cosine",cos)
C5=np.asarray(W["conv5_w"]).reshape(128,-1)
W6=np.asarray(W["conv6_w"])
K6in=np.einsum("oihw,ojhw->ij",W6,W6)
print("healthy conv5-output vs conv6-input")
compare(C5,K6in)
C6=W6.reshape(128,-1)
A=np.asarray(W["fc1_w"])
print("healthy conv6-output vs faulted fc1-input")
compare(C6,A.T@A)
# Other healthy interfaces with uncomplicated channel connectivity.
C2=np.asarray(W["conv2_w"]).reshape(64,-1)
W3=np.asarray(W["conv3_w"])
K3in=np.einsum("oihw,ojhw->ij",W3,W3)
print("healthy conv2-output vs conv3-input")
compare(C2,K3in)
C1=np.asarray(W["conv1_w"]).reshape(32,-1)
W2=np.asarray(W["conv2_w"])
K2in=np.einsum("oihw,ojhw->ij",W2,W2)
print("healthy conv1-output vs conv2-input")
compare(C1,K2in)
