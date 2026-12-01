# WHY: Measure weight-only linear and quadratic coefficient tensors and constant directions.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; C=D["fc2_w"]
ga=D["bn6_gamma"]; be=D["bn6_beta"]
s=ga/np.sqrt(D["bn6_var"]+1e-5)
F=D["conv6_w"].reshape(128,-1)*s[:,None]
b=s*(D["conv6_b"]-D["bn6_mean"])+be
alpha=ndtr(be/ga)
phi=np.exp(-.5*(be/ga)**2)/np.sqrt(2*np.pi)
m=ga*phi+be*alpha
M=(A*alpha)@F
u,sv,vt=np.linalg.svd(M,full_matrices=False)
print("alpha range",np.quantile(alpha,[0,.1,.5,.9,1]))
print("fc1 row sum",np.quantile(A.sum(1),[0,.1,.5,.9,1]))
print("fc1 bias",np.quantile(D["fc1_b"],[0,.1,.5,.9,1]))
for name,v in [("A ones",A@np.ones(128)),("A Gaussian BN mean",A@m),("effective bias",D["fc1_b"]+A@(alpha*b+ga*phi))]:
    print(name,"norm",np.linalg.norm(v),"quantiles",np.quantile(v,[0,.1,.5,.9,1]))
    print("outside top-12 left span",np.linalg.norm(v-u[:,:12]@(u[:,:12].T@v)))
# Frobenius norms of symmetric coefficient tensors, evaluated by Gram contractions.
# No inputs, network outputs, or hidden activations are computed.
G=F@F.T
for Bname,B in [("fc1",A),("fc2 fc1",C@A)]:
    lin=(B*alpha)@F
    B2=B*(.5*phi/ga)
    norm2=np.sum((B2.T@B2)*(G**2))
    norm1=np.sum(lin*lin)
    print(Bname,"linear coefficient norm^2",norm1,"quadratic coefficient norm^2",norm2,
          "quadratic ratio",norm2/norm1)
print("alpha-weighted product spectrum",np.round(sv[:24],5))
print("rank12 relative Frobenius residual",np.linalg.norm(sv[12:])/np.linalg.norm(sv))
# Inspect spatial separability, relevant because final spatial averaging follows layer 6.
T=F.reshape(128,128,7)
p=np.arange(-3,4)
q=(8-np.abs(p))/8
K=np.einsum("oik,k->oi",T,q)
for name,R in [("full",M),("spatial mean", (A*alpha)@K)]:
    ss=np.linalg.svd(R,compute_uv=False)
    print(name,"top12 energy",np.sum(ss[:12]**2)/np.sum(ss**2))
np.savez("/work/linear_analysis.npz",F=F,b=b,alpha=alpha,phi=phi,mean=m,M=M,u=u,sv=sv,vt=vt)
