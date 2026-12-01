# WHY: Compare class relationships and filter preferences through algebraic weight products.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
C=F-F.mean(0)
A=np.asarray(W["fc1_w"])
def cos(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print("fc1 row sum quantiles:",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
for name,X in [("all",C@A),("positive_fc1",C@np.maximum(A,0)),
               ("positive_fc2",np.maximum(C,0)@A)]:
    print(name,"cosine:\n",cos(X))
M={i:np.asarray(W[f"conv{i}_w"]).sum((2,3)) for i in [2,3,5,6]}
V=np.asarray(W["conv4_w"]).sum((2,3))
M4=np.eye(96)
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]+=0.5*V[g*24:(g+1)*24]
X=C@A
for i in [6,5,4,3,2]:
    X=X@(M4 if i==4 else M[i])
    print("back to conv",i-1,"cos:\n",cos(X))
K=np.asarray(W["conv1_w"])
colors=K.sum((2,3))
print("conv1 DC RGB:\n",colors)
print("conv1 biases:",W["conv1_b"])
print("linear class conv1 weights:\n",X)
print("linear class RGB:",X@colors)
np.savez("/work/head_geometry.npz", C=C, A=A, linear_conv1=X, colors=colors)
