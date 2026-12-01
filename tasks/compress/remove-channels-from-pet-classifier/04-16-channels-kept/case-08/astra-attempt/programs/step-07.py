# WHY: Audit the factorization using weight residuals and the exact linear pooling operator.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
from tensor_compress import load_factorizer,coeff
f=load_factorizer()
x=np.load("/work/best_factor.npz")["x"]
loss,V,t,C,res=f.components(x)
out=f.arrays(x)
p=ndtr(f.beta/f.gamma); pn=ndtr(t)
M=(f.F*p[None,:])@f.A
N=(C*pn[None,:])@out["conv6_w"].reshape(16,-1)
T=np.load("/work/weight_geometry.npz")["poolmap"]
def pool(M):
    return (M.reshape(M.shape[0],128,7)@T).reshape(M.shape[0],-1)
for name,L,R in [("raw linear",M,N),("pooled linear",pool(M),pool(N)),
                 ("downstream weighted raw linear",f.outroot@M,f.outroot@N),
                 ("downstream weighted pooled linear",f.outroot@pool(M),f.outroot@pool(N))]:
    print(name,"relative squared residual",np.linalg.norm(L-R)**2/np.linalg.norm(L)**2)
for name,a in out.items():
    print(name,"shape",a.shape,"norm",np.linalg.norm(a),"range",a.min(),a.max())
print("source fc1 bias norm",np.linalg.norm(f.c))
print("candidate/source best directional cosine quantiles",np.quantile(np.max(f.Q@V.T,axis=0),[0,.25,.5,.75,1]))
print("candidate effective source mixing norms",np.linalg.norm(np.linalg.solve((f.Q*f.gamma[:,None]).T,V.T).T,axis=1))
# Lift filters into the eight vertical positions, strictly as weight tensors.
Aunit=f.A/np.linalg.norm(f.A,axis=1,keepdims=True)
Q=Aunit.reshape(128,128,7)
L=np.zeros((8,128,128,8))
for pos in range(8):
    for k in range(7):
        loc=pos+k-3
        if 0<=loc<8:
            L[pos,:,:,loc]=Q[:,:,k]
L=L.reshape(8,128,-1)
sc,_=coeff(f.beta/f.gamma,(1,2,4))
for degree,cc in zip((1,2,4),sc):
    D=f.Fw*(f.gamma*cc)[None,:]
    DD=D.T@D
    local=np.sum(DD*(Aunit@Aunit.T)**degree)
    pooled=0.
    for i in range(8):
        for j in range(8):
            pooled+=np.sum(DD*(L[i]@L[j].T)**degree)/64
    print("degree",degree,"vertical-pooling/local tensor ratio",pooled/local)
