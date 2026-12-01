# WHY: Derive an affine sensor correction analytically from posterior moments.
# The error calculations concern sensor readings and weight matrices, not network behavior.
import numpy as np
D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
C=M["C"]; mu=D["mu"]
pairs=D["planes"].astype(int)
params=np.load("/work/sensor_parameters.npy",mmap_mode="r")
w=np.load("/work/sensor_weights.npy")
EA=np.zeros((12,12))
EACAT=np.zeros((12,12))
Et=np.zeros(12)
Ett=np.zeros((12,12))
EB=np.zeros((12,12))
EBt=np.zeros(12)
for start in range(0,len(w),4096):
    stop=min(start+4096,len(w))
    v=params[start:stop]; ww=w[start:stop]
    A=np.zeros((len(v),12,12))
    B=np.zeros_like(A)
    for b,(i,j) in enumerate(pairs):
        c=np.cos(v[:,b]);s=np.sin(v[:,b]);g=np.exp(v[:,6+b])
        A[:,i,i]=A[:,j,j]=g*c
        A[:,i,j]=-g*s; A[:,j,i]=g*s
        B[:,i,i]=B[:,j,j]=c/g
        B[:,i,j]=s/g; B[:,j,i]=-s/g
    t=A@mu+v[:,12:]
    EA+=np.einsum("n,nij->ij",ww,A)
    EACAT+=np.einsum("n,nij->ij",ww,A@C@A.swapaxes(1,2))
    Et+=ww@t
    Ett+=np.einsum("n,ni,nj->ij",ww,t,t)
    EB+=np.einsum("n,nij->ij",ww,B)
    EBt+=np.einsum("n,nij,nj->i",ww,B,t)
V=EACAT+Ett-np.outer(Et,Et)
V=(V+V.T)/2
cross=C@EA.T
L=np.linalg.solve(V,cross.T).T
U=C-cross@np.linalg.solve(V,cross.T)
U=(U+U.T)/2
H=D["W1"]@D["P"]
print("estimated new-sensor population mean",Et)
print("Bayes-linear map",L)
print("source-space residual covariance eigenvalues",np.linalg.eigvalsh(U))
print("source-space residual standard deviations",np.sqrt(np.diag(U)))
print("fraction of source variance left uncertain",np.trace(U)/np.trace(C))
print("first-layer weight-projected residual variances",np.diag(H@U@H.T))
print("whitened residual eigenvalues",np.linalg.eigvalsh(D["P"]@U@D["P"].T))

# Algebraic comparison of affine estimators, using second moments alone.
def sensor_risk(K,center):
    bias=K@(Et-center)
    R=C-K@cross.T-cross@K.T+K@V@K.T+np.outer(bias,bias)
    return np.trace(R),np.trace(H@R@H.T)
Kmean=np.linalg.inv(EA)
center_inverse=np.linalg.solve(EB,EBt)
print("affine raw-space / weight-projected MSE")
print("uncertainty-aware",sensor_risk(L,Et))
print("inverse of posterior mean A",sensor_risk(Kmean,Et))
print("mean inverse sensor map",sensor_risk(EB,center_inverse))
np.savez("/work/correction_moments.npz",EA=EA,EACAT=EACAT,Et=Et,Ett=Ett,
         V=V,L=L,U=U,EB=EB,EBt=EBt)
names=["mu","P","W1","b1","W2","b2","W3","b3"]
net={k:np.array(D[k],dtype=np.float64) for k in names}
net["mu"]=Et.astype(np.float64)
net["P"]=(D["P"]@L).astype(np.float64)
np.savez("/work/answer.npz",**net)
print("Wrote /work/answer.npz; nonlinear-layer tensors are unchanged.")
