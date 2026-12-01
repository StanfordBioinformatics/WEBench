# WHY: Compare class directions through weight matrices and inspect first-layer colour/texture kernels; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
def cos(X):
    return X@X.T/np.maximum(np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),1e-30)
print("fc2 @ fc1 cosine:\n",cos(F@A))
print("positive fc2 @ fc1 cosine:\n",cos(np.maximum(F,0)@A))
print("centered fc2 cosine:\n",cos(F-F.mean(axis=0)))
K={i:np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
G=np.zeros((96,96))
for group in range(4):
    G[group*24:(group+1)*24,group*24:(group+1)*24]=K[4][group*24:(group+1)*24]
K[4]=np.eye(96)+G
D=F@A
maps={"fc1":D}
for i in [6,5,4,3,2]:
    D=D@K[i]
    maps[f"conv{i-1}"]=D
    print("signed projection to",i-1,":\n",cos(D))
D=np.maximum(F,0)@A
for i in [6,5,4,3,2]:
    D=np.maximum(D,0)@K[i]
    maps[f"guided_conv{i-1}"]=D
    print("positive-direction projection to",i-1,":\n",cos(D))
C=np.asarray(W["conv1_w"])
dc=C.sum(axis=(2,3))
gray=C.mean(axis=1)
texture=np.linalg.norm(gray-gray.mean(axis=(1,2),keepdims=True),axis=(1,2))
print("conv1 channels: norm, DC-R,DC-G,DC-B, gray-texture")
print(np.column_stack([np.linalg.norm(C.reshape(32,-1),axis=1),dc,texture]))
print("signed class to conv1 coefficients:\n",maps["conv1"])
print("positive-direction class to conv1 coefficients:\n",maps["guided_conv1"])
np.savez("/work/path_analysis.npz",**maps)
