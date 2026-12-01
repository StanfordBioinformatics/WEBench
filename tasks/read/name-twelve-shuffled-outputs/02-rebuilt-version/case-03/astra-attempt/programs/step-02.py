# WHY: Compare class directions in weight space and back-project them through spatially summed weight matrices.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
w=np.load("/work/original.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=w["fc2_w"]
Ac=A-A.mean(0)
def cos(a):
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    return a@a.T
print("fc2 bias",w["fc2_b"])
print("fc2 norms",np.linalg.norm(A,axis=1))
print("fc2 centered cosines\n",cos(Ac))
B=Ac@w["fc1_w"]
print("fc2@fc1 cosines\n",cos(B))
M4=np.eye(96)
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]+=w["conv4_w"][g*24:(g+1)*24].sum((2,3))
D=B@w["conv6_w"].sum((2,3))@w["conv5_w"].sum((2,3))@M4
D=D@w["conv3_w"].sum((2,3))@w["conv2_w"].sum((2,3))
print("linear algebra class-to-conv1 directions\n", D)
print("class RGB summed filters\n",D@w["conv1_w"].sum((2,3)))
print("conv1 RGB filter sums\n",w["conv1_w"].sum((2,3)))
print("conv1 biases\n",w["conv1_b"])
np.savez("/work/weight_directions.npz",class_fc1=Ac,class_conv6=B,class_conv1=D)
