# WHY: Fold the moment-based sensor estimate and its uncertainty into mu and P.
# This is an analytic affine reconstruction using parameter moments, not
# fitting outputs, activations, labels, or individual input examples.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
H=np.load("/work/sensor_posterior.npz")
p=H["params"].reshape(-1,12)
beta=H["beta"].reshape(-1,12)
planes=D["planes"].astype(int)
C=M["C"]
P=D["P"]
Croot=np.linalg.inv(P)
N=len(p)
A=np.zeros((N,12,12))
for b,(i,j) in enumerate(planes):
    g=np.exp(p[:,6+b])
    c,s=np.cos(p[:,b]),np.sin(p[:,b])
    A[:,i,i]=A[:,j,j]=g*c
    A[:,i,j]=-g*s
    A[:,j,i]=g*s

# Future deployment mean and covariance, marginalized over sensor uncertainty.
eta=np.einsum("nij,j->ni",A,D["mu"])+beta
center=eta.mean(axis=0)
eta0=eta-center
meanA=A.mean(axis=0)
V=np.mean(A@C@A.transpose(0,2,1),axis=0)+eta0.T@eta0/N
V=(V+V.T)/2
# Cov(z, x') = C^(1/2) E[A]^T, where source z has mean 0 and covariance I.
cross=Croot@meanA.T
K=np.linalg.solve(V,cross.T).T
R=np.eye(12)-K@cross.T
R=(R+R.T)/2

keys=("mu","P","W1","b1","W2","b2","W3","b3")
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in keys}
answer["mu"]=np.asarray(center,dtype=np.float64)
answer["P"]=np.asarray(K,dtype=np.float64)
assert set(answer)==set(keys)
for k,a in answer.items():
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/reconstruction_summary.npz",
         mean_sensor_matrix=meanA,mean_deployment=center,
         deployment_covariance=V,normalized_error_covariance=R)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("Written /work/answer.npz")
print("Deployment center:",center)
print("Model-based normalized reconstruction error eigenvalues:",
      np.linalg.eigvalsh(R))
print("Model-based normalized reconstruction MSE:",np.trace(R))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],D[k]) for k in keys[2:]))
print("Maximum submitted magnitude:",
      max(np.max(np.abs(a)) for a in answer.values()))
print("No network execution or accuracy test was performed.")
