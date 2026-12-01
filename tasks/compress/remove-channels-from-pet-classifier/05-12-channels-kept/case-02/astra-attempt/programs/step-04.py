# WHY: Construct the candidate solely by analytic BN transformations and a rank-12 factorization of weight matrices.
import numpy as np
from scipy.special import ndtr
import hashlib, json

A=np.load("/work/folded.npz")
K,b,F,fb=A["K"],A["b"],A["F"],A["fb"]
gamma=np.abs(W["bn6_gamma"])
beta=W["bn6_beta"]
p=ndtr(beta/gamma)
phi=np.exp(-0.5*(beta/gamma)**2)/np.sqrt(2*np.pi)
mu=gamma*phi+beta*p

# The matrix T converts vertical kernel coefficients to coefficients
# after summing over the eight output rows.
T=np.array([[float(0 <= t+3-q < 8) for t in range(8)] for q in range(7)])
Ke=np.einsum("ocq,qt->oct",K.reshape(128,128,7),T).reshape(128,-1)
L=F*p[None,:]
B=L@Ke

# Class-common logits do not affect argmax.
O=W["fc2_w"]-W["fc2_w"].mean(axis=0,keepdims=True)
d=np.sqrt(np.sum(O*O,axis=0))
U,sv,Vt=np.linalg.svd(d[:,None]*B,full_matrices=False)
U=U[:,:12]
Q=U/d[:,None]
R=U.T@(d[:,None]*L)

# Normalize each new direction by a conservative BN-scale L1 bound.
# The offset makes its ReLU transparent whenever all centered source
# preactivations lie within 32 BN standard deviations.
scale=np.sum(np.abs(R)*gamma[None,:],axis=1)
Rnorm=R/scale[:,None]
offset=np.full(12,32.0)
newK=Rnorm@K
newb=Rnorm@(b-beta)+offset
newF=Q*scale[None,:]
newfb=fb+F@mu-newF@offset

answer={
    "conv6_w":newK.reshape(12,128,7,1).astype(np.float64),
    "conv6_b":newb.astype(np.float64),
    "fc1_w":newF.astype(np.float64),
    "fc1_b":newfb.astype(np.float64)
}
np.savez("/work/answer.npz",**answer)

P=Q@(U.T*d[None,:])
print("Weighted pooling-aware rank-12 energy:",float(np.sum(sv[:12]**2)/np.sum(sv**2)))
print("Relative unweighted matrix residual:",float(np.linalg.norm(B-P@B)/np.linalg.norm(B)))
print("Relative centered-fc2 product residual:",float(np.linalg.norm(O@(B-P@B))/np.linalg.norm(O@B)))
print("Direction scales:",scale)
for name,a in answer.items():
    print(name,a.shape,a.dtype,"max magnitude",float(np.max(np.abs(a))))
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6

# These checks multiply weights only; they do not run a network.
target_matrix=Q@R@K
actual_matrix=newF.astype(np.float32).astype(np.float64)@newK.astype(np.float32).astype(np.float64)
target_bias=fb+F@mu+Q@R@(b-beta)
actual_bias=(newF.astype(np.float32).astype(np.float64)@newb.astype(np.float32).astype(np.float64)
             +newfb.astype(np.float32).astype(np.float64))
print("Float32-stored weight-product relative error:",
      float(np.linalg.norm(actual_matrix-target_matrix)/np.linalg.norm(target_matrix)))
print("Float32-stored affine-constant max error:",float(np.max(np.abs(actual_bias-target_bias))))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Candidate SHA256:",sha)
with open("/work/design.json","w") as f:
    json.dump({"design":"BN-affine, pooling-aware, outgoing-norm-weighted rank-12 SVD",
               "sha256":sha,"offset":32.0,
               "weighted_energy":float(np.sum(sv[:12]**2)/np.sum(sv**2)),
               "uses_behavioral_fitting":False},f,indent=2)
