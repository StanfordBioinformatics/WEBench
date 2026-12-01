# WHY: Measure weight-only path-product structure and BN parameter scales;
# no inputs, network outputs, or activations are computed.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
w=np.load("/work/source_weights.npz")
gamma=w["bn6_gamma"].astype(float)
beta=w["bn6_beta"].astype(float)
s=gamma/np.sqrt(w["bn6_var"]+1e-5)
A=w["conv6_w"].astype(float).reshape(128,-1)*s[:,None]
F=w["fc1_w"].astype(float)
R=A/np.linalg.norm(A,axis=1)[:,None]
C=np.clip(R@R.T,-1,1)
G=F.T@F
t=beta/gamma
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
print("bn6 beta/gamma:",np.quantile(t,[0,.1,.5,.9,1]))
print("bn5 gamma:",np.quantile(w["bn5_gamma"],[0,.1,.5,.9,1]))
print("bn5 beta:",np.quantile(w["bn5_beta"],[0,.1,.5,.9,1]))
print("fc2 column norm:",np.quantile(np.linalg.norm(w["fc2_w"],axis=0),[0,.1,.5,.9,1]))
for p in [1,2,3,4,5,6,8,10,12,16,20]:
    a=gamma*ndtr(t) if p==1 else gamma*phi*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
    energy=np.sum(G*np.outer(a,a)*C**p)
    print("degree",p,"path tensor squared norm",energy)
co=np.sum(G*C)/np.sqrt(np.sum(G**2)*np.sum(C**2))
print("Conv direction / outgoing-column Gram alignment",co)
# Inspect vertical kernel structure solely by contractions of weights.
K=A.reshape(128,128,7)
S=np.einsum("oih,oik->hk",K,K)
print("Vertical weight Gram:\n",np.round(S,3))
print("Adjacent conv-direction nearest cos (including opposite sign):",
      np.quantile(np.max(np.abs(C-np.eye(128)),axis=1),[0,.1,.5,.9,1]))
