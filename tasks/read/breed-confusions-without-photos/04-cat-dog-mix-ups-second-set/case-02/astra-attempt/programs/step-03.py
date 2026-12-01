# WHY: Compare weight-only class directions and transport them through convolution weights.
import numpy as np
w=np.load("/work/weights_copy.npz")
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
def cos(A):
    return A@A.T/np.maximum(np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),1e-15)
A=w["fc2_w"]-w["fc2_w"].mean(0)
B=A@w["fc1_w"]
print("centered fc2 norms",np.round(np.linalg.norm(A,axis=1),3))
print("fc2*fc1 cosine\n",np.round(cos(B),2))
np.save("/work/head_directions.npy",B)
for l in (6,5):
    K=w[f"conv{l}_w"]
    B=B@K.sum((2,3))
    print("through",l,"norm",np.round(np.linalg.norm(B,axis=1),3))
    print(np.round(cos(B),2))
K=np.zeros((96,96))
for gr in range(4):
    K[gr*24:(gr+1)*24,gr*24:(gr+1)*24]=w["conv4_w"][gr*24:(gr+1)*24].sum((2,3))
B=B@(np.eye(96)+K)
for l in (3,2):
    B=B@w[f"conv{l}_w"].sum((2,3))
print("conv1-channel directions top")
for j in range(8):
    order=np.argsort(B[j])
    print(names[j], "positive",order[-6:][::-1].tolist(),"negative",order[:6].tolist())
C=w["conv1_w"].sum((2,3))
print("linear weight-product RGB directions\n",np.round(B@C,3))
print("conv1 filters RGB sums and spatial energy")
for i in range(32):
    K=w["conv1_w"][i]
    print(i,"RGB",np.round(C[i],2),"std",round(float(K.std()),3),"bias",round(float(w["conv1_b"][i]),3))
np.save("/work/linear_conv1_directions.npy",B)
