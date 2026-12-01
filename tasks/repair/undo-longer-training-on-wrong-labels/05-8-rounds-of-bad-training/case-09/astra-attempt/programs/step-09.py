# WHY: Estimate analytic low-rank reversal coefficients from unchanged-convolution/head Gram agreement only.
import numpy as np
from scipy.optimize import least_squares
A=np.array(W["fc1_w"]); C=np.array(W["conv6_w"]).reshape(128,-1)
z=np.load("/work/robust_weight_decomposition.npz")
B=z["coef05"][:,:-1]@z["Q"].T
B-=B.mean(0)
S=np.array([2,5,7,9,10,11]); targets=np.array([8,4,8,4,8,4])
D=B[targets]-B[S]
o=np.ones(128)/np.sqrt(128)
d=D.mean(0)
G0=np.outer(d,o)
F=B[S]@A
F-=np.outer(F@o,o)
G1=D.T@F
GC=C@C.T
mask=~np.eye(128,dtype=bool)
def run(name,weight,fit_common=True,nonnegative=True):
 X0=A*weight
 CC=GC*np.outer(weight,weight)
 m=mask
 base=CC[m]
 def fun(par):
  ca,eta,scale=par
  AA=(A-ca*G0-eta*G1)*weight
  return (AA.T@AA)[m]-scale*base
 bounds=([0,0,0],[5,3,5]) if nonnegative else ([-5,-3,0],[5,3,5])
 opt=least_squares(fun,[1.,.1,1.2],bounds=bounds,xtol=1e-11,ftol=1e-11,gtol=1e-11)
 ca,eta,scale=opt.x
 AA=A-ca*G0-eta*G1
 initial=np.linalg.norm((X0.T@X0)[m]-(np.dot((X0.T@X0)[m],base)/np.dot(base,base))*base)
 print(name,"coeff common, class, gram-scale",np.round(opt.x,5),
       "relative Gram residual improvement",round(1-np.linalg.norm(opt.fun)/initial,4),
       "edit norm",round(np.linalg.norm(AA-A),4))
 print("row means range",np.round([AA.mean(1).min(),AA.mean(1).max(),AA.mean(1).std()],4))
 print("output weight-product norms",np.round(np.linalg.norm(B@AA,axis=1),3))
 return opt.x
p1=run("raw positive",np.ones(128))
p2=run("raw unconstrained",np.ones(128),nonnegative=False)
p3=run("conv-normalized positive",1/np.sqrt(np.diag(GC)))
p4=run("conv-normalized unconstrained",1/np.sqrt(np.diag(GC)),nonnegative=False)
print("common-only least-squares removal coefficient",np.dot(d,A@o)/np.dot(d,d))
print("G1 singular values",np.round(np.linalg.svd(G1,compute_uv=False)[:8],4))
print("Gram alignment at fixed strengths")
for ca in [0,1,1.85]:
 for eta in [0,.15,.3,.6]:
  AA=A-ca*G0-eta*G1
  X=(AA.T@AA)[mask]; Y=GC[mask]
  scale=np.dot(X,Y)/np.dot(Y,Y)
  print(ca,eta,"correlation",round(np.corrcoef(X,Y)[0,1],4),
        "resid",round(np.linalg.norm(X-scale*Y),3))
np.savez("/work/weight_reversal_model.npz",B=B,D=D,G0=G0,G1=G1,
         raw=p1,normalized=p3)
