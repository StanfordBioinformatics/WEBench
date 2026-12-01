# WHY: Define a weight-tensor factorization objective and inspect its algebraic energy.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
from scipy.linalg import eigh
z=np.load("/work/folded.npz"); w=np.load("/work/source_weights.npz")
K=z["K"].reshape(128,-1); F=z["F"]; b=z["b"]
st=np.load("/work/analysis_stats.npz")
# A diagonal weight metric from BN5 marginal scales and convolution padding occupancy.
occupancy=np.array([5,6,7,8,7,6,5],dtype=float)/8
m=st["m5"]; v=st["v5"]
metric=np.sqrt((v[:,None]*occupancy[None,:]+
                m[:,None]**2*occupancy[None,:]*(1-occupancy[None,:])).reshape(-1))
B=K*metric
norm=np.linalg.norm(B,axis=1)
C=(B@B.T)/np.outer(norm,norm)
lam,E=eigh(C)
U=E*np.sqrt(np.maximum(lam,0))[None,:]
gamma=w["bn6_gamma"].astype(float)
beta=w["bn6_beta"].astype(float)
t=beta/gamma
O=F*gamma[None,:]
phi=np.exp(-0.5*t*t)/np.sqrt(2*np.pi)
coef=np.column_stack([ndtr(t)]+[
    phi*eval_hermitenorm(n-2,-t)/np.sqrt(math.factorial(n)) for n in range(2,7)])
energy=[]
for n in range(1,7):
    kn=coef[:,n-1,None]*coef[None,:,n-1]*C**n
    energy.append(float(np.sum((O.T@O)*kn)))
print("Weight tensor squared norms, orders 1..6:",energy)
print("Total:",sum(energy))
print("Metric cosine vs plain cosine correlation:",
      np.corrcoef(C.ravel(),st["C"].ravel())[0,1])
print("Direction Gram eigenvalue range:",lam[0],lam[-1])
print("Effective source amplitude Frobenius norm:",np.linalg.norm(O))
# Recover physical filters from coordinates by a linear weight-space map.
V=gamma[:,None]*U
P=np.linalg.solve(V,K)
pb=np.linalg.solve(V,b-beta)
print("Coordinate reconstruction relative error:",np.linalg.norm(V@P-K)/np.linalg.norm(K))
np.savez("/work/tensor_setup.npz",U=U,O=O,t=t,coef=coef,
         K=K,b=b,F=F,d=z["d"],gamma=gamma,beta=beta,
         P=P,pb=pb,C=C,energy=np.array(energy),metric=metric)
