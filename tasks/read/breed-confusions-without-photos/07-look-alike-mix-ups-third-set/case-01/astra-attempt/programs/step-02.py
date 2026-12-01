# WHY: Compare class directions through spatially summed weight matrices, without inputs or activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
M={}
for i in range(1,7):
    a=np.asarray(W[f"conv{i}_w"])
    if i==4:
        m=np.zeros((96,96))
        for g in range(4):
            m[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24].sum((2,3))
        M[i]=np.eye(96)+m
    else:
        M[i]=a.sum((2,3))
H=W["fc2_w"]@W["fc1_w"]
groups=[[0,1,3,7],[2,4,5,6]]
C=H.copy()
for group in groups: C[group]-=C[group].mean(0)
for i in range(6,0,-1):
    C=C@M[i]
    print("product through",i,"row norms",np.linalg.norm(C,axis=1))
    if i==1: print("RGB class contrasts\n",C)
print("conv1 RGB sums and bias")
print(np.c_[M[1],W["conv1_b"]])
# Compare head alignment with convolutional channel biases: a weight-only statistic.
print("head direction / conv6 bias inner products",H@W["conv6_b"])
print("attention/head cosines",H@W["attn_q"]/(np.linalg.norm(H,axis=1)*np.linalg.norm(W["attn_q"])))
# Store immutable copies for later algebraic analysis.
np.savez("/work/source_weights.npz",**W)
