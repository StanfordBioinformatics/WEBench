# WHY: Inspect BN-derived scalar moments and preceding-layer weight Gram matrices.
# These are aggregate weight calculations, not evaluations on example inputs.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/analysis.npz")
A,b,F=D["A"],D["b"],D["F"]
g5=np.asarray(W["bn5_gamma"],float)
b5=np.asarray(W["bn5_beta"],float)
t5=b5/g5
q5=ndtr(t5); p5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mu5=g5*(p5+t5*q5)
v5=g5*g5*((1+t5*t5)*q5+t5*p5-(p5+t5*q5)**2)
A5=np.asarray(W["conv5_w"],float).reshape(128,-1)
N5=A5/np.linalg.norm(A5,axis=1)[:,None]
G5=N5@N5.T
C5=np.outer(g5*q5,g5*q5)*G5
for n in range(2,31):
    cn=g5*p5*eval_hermitenorm(n-2,-t5)/np.sqrt(factorial(n))
    C5+=np.outer(cn,cn)*G5**n
C5+=np.diag(np.maximum(v5-np.diag(C5),0))
Ac=A.reshape(128,128,7)
K=np.einsum("ict,cd,jdt->ij",Ac,C5,Ac)
ga=np.asarray(W["bn6_gamma"],float)
be=np.asarray(W["bn6_beta"],float)
print("BN5 scalar mean/var quantiles",np.quantile(mu5,[0,.25,.5,.75,1]),np.quantile(v5,[0,.25,.5,.75,1]))
print("BN6 variance / Gram propagated variance quantiles",np.quantile(ga**2/np.diag(K),[0,.1,.5,.9,1]))
print("conv6 tap squared weight fraction",np.sum(Ac**2,axis=(0,1))/np.sum(Ac**2))
# Kernel sums against a scalar-moment vector, with known valid-padding masks.
P=np.load("/work/moment_constants.npz")["P"]
V=np.array([[float(0<=r+j-3<8) for j in range(7)] for r in range(8)])
mu6=np.einsum("ict,c,rt->ir",Ac,mu5,V)+b[:,None]
print("BN6 moment discrepancy rms",np.sqrt(np.mean((mu6.mean(axis=1)-be)**2)))
print("BN6 spatial mean variation rms",np.sqrt(np.mean((mu6-mu6.mean(axis=1,keepdims=True))**2)))
Kn=K/np.sqrt(np.diag(K)[:,None]*np.diag(K)[None,:])
G=np.load("/work/factorization.npz")["G"]
print("two local Gram eigenspectra",np.linalg.eigvalsh(G)[::-1][:16],np.linalg.eigvalsh(Kn)[::-1][:16])
print("two local Gram correlation",np.corrcoef(G[np.triu_indices(128,1)],Kn[np.triu_indices(128,1)])[0,1])
np.savez("/work/prior_geometry.npz",C5=C5,mu5=mu5,v5=v5,K=K,Kn=Kn,mu6=mu6)
