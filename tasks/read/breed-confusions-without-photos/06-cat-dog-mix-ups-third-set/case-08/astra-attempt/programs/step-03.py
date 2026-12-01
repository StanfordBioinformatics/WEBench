# WHY: Back-project label directions through weight matrices to inspect color-related structure; no input or forward activations are computed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]-W["fc2_w"].mean(0)
C4=np.zeros((96,96))
for g in range(4):
    C4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
C4+=np.eye(96)
mats=[W["fc1_w"],W["conv6_w"].sum((2,3)),W["conv5_w"].sum((2,3)),
      C4,W["conv3_w"].sum((2,3)),W["conv2_w"].sum((2,3)),W["conv1_w"].sum((2,3))]
for mode in ["signed","positive-matrices","relu-backprojection"]:
    D=F.copy()
    for i,M in enumerate(mats):
        if mode=="positive-matrices":
            M=np.maximum(M,0)
        D=D@M
        if mode=="relu-backprojection" and i<len(mats)-1:
            D=np.maximum(D,0)
        D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-30)
        if i in [0,1,2,3,4,5]:
            Dc=D-D.mean(0)
            if i==5:
                K=Dc@W["conv1_w"].reshape(32,-1)
                print(mode,"conv1-kernel RGB mean",K.reshape(8,3,3,5).mean((2,3)))
    print(mode, "RGB directions\n",D)
print("conv1 channel RGB spatial sums\n",W["conv1_w"].sum((2,3)))
print("conv1 bias",W["conv1_b"])
