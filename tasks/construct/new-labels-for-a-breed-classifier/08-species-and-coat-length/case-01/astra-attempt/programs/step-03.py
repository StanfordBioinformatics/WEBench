# WHY: Derive a regularized four-class aggregation entirely from source-head covectors.
import numpy as np
Z=np.load("/work/source_weights.npz")
A=Z["fc2_w"]-Z["fc2_w"].mean(0)
b=Z["fc2_b"]-Z["fc2_b"].mean()
groups=[[3,4],[0,1,2,5],[10,11,12,13,14,16,18,19],[6,7,8,9,15,17]]
S=np.zeros((4,20))
for j,g in enumerate(groups): S[j,g]=1
P=S/S.sum(1,keepdims=True)
H=np.eye(20)-np.ones((20,20))/20
E=np.eye(20)-S.T@P
R=E@A
C=P@A
lam=float(np.sum(R*R)/16)
# Q = lambda (lambda I + R^T R)^-1, expressed through a 20x20 solve.
Q=np.eye(128)-R.T@np.linalg.solve(R@R.T+lam*np.eye(20),R)
# L maps original breed logits to the regularized group covectors.
L=P@(np.eye(20)-A@R.T@np.linalg.solve(R@R.T+lam*np.eye(20),E))@H
D=C@Q
assert np.allclose(D,L@A,atol=1e-12)
metric_norm=np.sqrt(np.einsum("ij,ij->i",D,C))
source_scale=float(np.sqrt(np.mean(np.sum(A*A,axis=1))))
T=source_scale*L/metric_norm[:,None]
B=T@A
bb=T@b
np.savez("/work/geometry_design.npz",
         transfer=T, base_w=B, base_b=bb, ridge=np.array(lam),
         source_scale=np.array(source_scale), metric_norm=metric_norm)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("within-group ridge scale",lam)
print("source RMS centered row norm",source_scale)
print("raw group norms",np.linalg.norm(C,axis=1))
print("regularized metric norms",metric_norm)
print("new row norms",np.linalg.norm(B,axis=1))
print("transferred biases",bb)
print("cosines against original group directions",
      np.einsum("ij,ij->i",B,C)/np.linalg.norm(B,axis=1)/np.linalg.norm(C,axis=1))
print("new inter-group cosine matrix",
      B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("breed-covector inner products (not network outputs)\n",B@A.T)
