# WHY: Construct a regularized pooled-space metric and inspect the linear versus higher directional tensors of the pair contrasts.
import numpy as np
from pathlib import Path
p=Path('/work/mergegeom.py')
p.write_text("""
import numpy as np
from math import factorial
from scipy.special import ndtr,eval_hermitenorm
def corr(C):
    return C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
def coords(W):
    G=np.load('/work/coord.npz')
    m=G['mu']; S=G['S']
    v=W['conv6_w']; X=v.reshape(128,-1); Y=v.sum((2,3))
    c=np.clip((corr(X@X.T)+corr(Y@Y.T))*.5,-1,1)
    prior=(np.sqrt(1-c*c)+(np.pi-np.arccos(c))*c-1)/(np.pi-1)
    # Shrink synthetic texture anisotropy toward filter-based correlations and common channel scales.
    scale=.72*S.diagonal()**.5+.28*np.mean(S.diagonal())**.5
    C=(.58*corr(S)+.39*prior+.03*np.eye(128))*np.outer(scale,scale)
    center=.72*m+.28*m.mean()
    return center,C
def signature(B,m,maxorder):
    s=np.linalg.norm(B,axis=1); n=B/s[:,None]; t=m/s
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi); gate=ndtr(t)
    k=[s*phi+m*gate,s*gate]
    for j in range(2,maxorder+1):
        k.append(s*phi*eval_hermitenorm(j-2,-t)/np.sqrt(float(factorial(j))))
    return n,np.array(k)
""")
import sys
sys.path.append('/work')
from mergegeom import coords,signature
np.set_printoptions(precision=2,suppress=True,linewidth=150)
mu,C=coords(W)
A=W['fc1_w']; F=W['fc2_w']; b=W['fc2_b']
B=A@np.linalg.cholesky(C)
n,k=signature(B,A@mu+W['fc1_b'],8)
r,t=W['redirect'].astype(int).T
V=(F[t]-F[r])/2; av=(F[t]+F[r])/2-F.mean(0)
def tensors(U):
    return [(U*ki)@(n@n.T)**i@(U*ki).T for i,ki in enumerate(k) if i>0]
H=tensors(V); Hm=tensors(av); Hfull=tensors(F-F.mean(0))
print('contrast offset', V@k[0]+(b[t]-b[r])/2)
print('first-order contrast lengths',np.diag(H[0])**.5)
print('second-order lengths',np.diag(H[1])**.5)
print('linear power fraction',np.diag(H[0])/np.diag(sum(H)))
print('pair means, first-order lengths',np.diag(Hm[0])**.5)
print('contrasts versus pair means, cosines under linear tensor metric')
L=k[1,:,None]*n
D=V@L; M=av@L
print(np.sum(D*M,1)/(np.linalg.norm(D,axis=1)*np.linalg.norm(M,axis=1)))
print('head offsets and tensor lengths (not evaluations on images)')
print((F-F.mean(0))@k[0]+b-b.mean())
print(np.sqrt(np.diag(sum(Hfull))))
print('pooled g mean vs q correlation',np.corrcoef(mu,W['attn_q'])[0,1])
