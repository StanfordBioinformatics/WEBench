# WHY: Compare weight-derived class directions and channel affinities; no image or activation is computed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W["fc2_w"]
H=W["fc1_w"]
def cos(A):
    return (A@A.T)/np.outer(np.linalg.norm(A,axis=1), np.linalg.norm(A,axis=1))
D=F@H
print("fc2@fc1 cosine",cos(D),sep="\n")
print("Centered head-product cosine",cos(D-D.mean(0)),sep="\n")
print("head product row norms",np.linalg.norm(D,axis=1))
print("class alignment with attention",D@W["attn_q"])
print("head direction/bias products",D@W["conv6_b"])
for name in ["conv6","conv5","conv3","conv2"]:
    A=W[name+"_w"].sum((2,3))
    if name=="conv3":
        R=W["conv4_w"].sum((2,3))
        B=np.eye(96)
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]+=R[g*24:(g+1)*24]
        D=D@B
    D=D@A
    print(name,"collapsed cosine",cos(D),sep="\n")
    print("direction norms",np.linalg.norm(D,axis=1))
    if name=="conv2":
        np.savez("/work/pathstats.npz",D1=D,head=F@H)
        C=W["conv1_w"].sum((2,3))
        print("Signed composite RGB directions",D@C,sep="\n")
        print("Conv1 channel weight sums RGB and biases:")
        print(np.column_stack((C,W["conv1_b"])))
        print("Class directions in conv1 channels",D,sep="\n")
