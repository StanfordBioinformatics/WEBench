# WHY: Compare label geometry and color/texture associations through weight products;
# no input, output, or hidden activation is computed.
import numpy as np
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def cos(A):
    return A@A.T / np.maximum(np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),1e-30)
A=D["fc2_w"]-D["fc2_w"].mean(axis=0)
B=A@D["fc1_w"]
print("Centered head cosine:\n",cos(A))
print("fc2 @ fc1 cosine:\n",cos(B))
C=[D[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)]
R=np.eye(96)
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]+=C[3][g*24:(g+1)*24]
P=B.copy()
for name,M in [("conv6",C[5]),("conv5",C[4]),("res4",R),("conv3",C[2]),("conv2",C[1])]:
    P=P@M
    print(name,"cosine:\n",cos(P))
    print(name,"row norms:",np.linalg.norm(P,axis=1))
print("Full signed RGB products:\n",P@C[0])
K=D["conv1_w"]
rgb=K.sum(axis=(2,3))
brightness=rgb.sum(axis=1)
edge=np.linalg.norm(K-K.mean(axis=(2,3),keepdims=True),axis=(1,2,3)) if False else np.sqrt(((K-K.mean(axis=(2,3),keepdims=True))**2).sum(axis=(1,2,3)))
print("conv1 features [RGB sums, bias, spatial variation norm]:")
print(np.column_stack([rgb,D["conv1_b"],edge]))
print("Head product signs, cosines with attention query:")
q=D["attn_q"]
print(B@q/(np.linalg.norm(B,axis=1)*np.linalg.norm(q)))
np.savez("/work/weight_geometry.npz", head=A, pool_product=B, first_product=P)
