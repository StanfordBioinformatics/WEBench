# WHY: Assess robustness of weight-only channel selections to regularized BASE centering estimates.
import numpy as np
from scipy.linalg import svd
np.set_printoptions(precision=4,suppress=True,linewidth=150)
tap=(8-np.abs(np.arange(7)-3))/8
S0=np.einsum("oik,k->oi",W["base_conv6_w"][:,:,:,0],tap)
b0=W["base_conv6_b"]
alpha=-np.dot(S0.sum(1),b0)/np.dot(S0.sum(1),S0.sum(1))
mu0=np.full(128,alpha)
U,s,Vt=svd(S0,full_matrices=False)
print("BASE centering matrix singular values",s[:8],s[-8:])
reference=np.load("/work/centering_scores.npz")
for lam in [1.,4.,16.,64.,256.]:
    mu=mu0+Vt.T@((s/(s*s+lam))*(U.T@(-b0-S0@mu0)))
    print("\nlambda",lam,"mu range",mu.min(),mu.max(),"std",mu.std(),"weight-bias residual RMS",np.sqrt(np.mean((b0+S0@mu)**2)))
    for p in ["A","B"]:
        S=np.einsum("oik,k->oi",W[p+"_conv6_w"][:,:,:,0],tap)
        z=W[p+"_conv6_b"]+S@mu
        c=np.maximum(z,0)
        r=W[p+"_fc1_b"]+W[p+"_fc1_w"]@c
        origc=np.argsort(reference[p+"_conv6_score"])[-64:]
        origh=np.argsort(reference[p+"_fc1_score"])[-64:]
        newc=np.argsort(z)[-64:]; newh=np.argsort(r)[-64:]
        print(p,"conv6 selection changes",np.setdiff1d(newc,origc),"fc1 selection changes",np.setdiff1d(newh,origh),
              "fc1 positive scores",np.sum(r>0))
for p in ["A","B"]:
    cc=np.argsort(reference[p+"_conv6_score"])[-64:]
    hh=np.argsort(reference[p+"_fc1_score"])[-64:]
    dc=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
    dh=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    print("\n",p,"selected conv6",np.sort(cc),"selected fc1",np.sort(hh))
    print("conv6 downstream delta median retained/discarded",np.median(dc[cc]),np.median(np.delete(dc,cc)))
    print("fc1 row delta median retained/discarded",np.median(dh[hh]),np.median(np.delete(dh,hh)))
    O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    print("fc2 column norm median retained/discarded",np.median(np.linalg.norm(O[:,hh],axis=0)),np.median(np.linalg.norm(np.delete(O,hh,axis=1),axis=0)))
