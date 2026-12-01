# WHY: Form weight-product tensors and architecture-derived pooling weights for a coupled low-rank decomposition.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
z=np.load("/work/folded.npz")
a=np.load("/work/weight_analysis.npz")
C,F,G,gamma,beta=[z["C"],z["F"],a["G"],z["gamma"],z["beta"]]
degree=8
unit=C/np.linalg.norm(C,axis=1)[:,None]
K=unit@unit.T
ev,V=np.linalg.eigh(K)
U=(V*np.sqrt(ev))@V.T
E=(G@F)*gamma[None,:]
t=beta/gamma
ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
coeff=np.empty((degree,128))
coeff[0]=ndtr(t)
for m in range(2,degree+1):
    coeff[m-1]=ph*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
EE=E.T@E
local=np.array([np.sum(EE*np.outer(co,co)*(K**(m+1))) for m,co in enumerate(coeff)])
# Embed the seven vertical taps at each of the eight output rows.
embedded=[]
kern=unit.reshape(128,128,7)
for r in range(8):
    e=np.zeros((128,128,8))
    for k in range(7):
        rr=r+k-3
        if 0<=rr<8:
            e[:,:,rr]=kern[:,:,k]
    embedded.append(e.reshape(128,-1))
pooled=np.zeros(degree)
for r in range(8):
    for s in range(8):
        kr=embedded[r]@embedded[s].T
        power=np.ones_like(kr)
        for m in range(degree):
            power*=kr
            pooled[m]+=np.sum(EE*np.outer(coeff[m],coeff[m])*power)/512.0
rho=pooled/local
rho/=rho[0]
print("Local weight tensor squared norms:",local)
print("Pooled weight tensor squared norms:",pooled)
print("Relative pooling factors:",rho)
print("Weight-row Gram eigenvalue range:",ev[[0,-1]])
print("Fraction of weighted tensor norm in each order:",rho*local/np.sum(rho*local))
np.savez("/work/tensor_setup.npz",C=C,U=U,E=E,G=G,gamma=gamma,beta=beta,
         coeff=coeff,rho=rho,local=local,pooled=pooled,degree=degree)
