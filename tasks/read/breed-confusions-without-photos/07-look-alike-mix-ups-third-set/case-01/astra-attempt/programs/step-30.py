# WHY: Summarize completed probes and compute additional weight-only class descriptors.
import numpy as np
from scipy.special import softmax, ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=150)
all_logits=[]
for j in range(8):
    a=np.concatenate([np.load(f"/work/pass_{1+j+8*p}.npz")["source__outputs"] for p in range(3)])
    all_logits.append(a)
    q=[0,1,3,7] if j in [0,1,3,7] else [2,4,5,6]
    print("breed",j,"prob",softmax(a,axis=1).mean(0),"quad",softmax(a[:,q],axis=1).mean(0))
    if j in [0,1]:
        print("0-1 by background", [round(float((a[k::4,0]-a[k::4,1]).mean()),3) for k in range(4)])
    if j in [2,5,6]:
        print("cat mean logits",a[:,[2,4,5,6]].mean(0))
np.save("/work/portrait_logits.npy",np.array(all_logits))
M={}
D={}
for i in range(1,7):
    a=np.asarray(W[f"conv{i}_w"])
    D[i]=np.linalg.norm(a.reshape(len(a),-1),axis=1)
    if i==4:
        m=np.zeros((96,96))
        for g in range(4): m[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24].sum((2,3))
        M[i]=np.eye(96)+m
    else: M[i]=a.sum((2,3))
A=W["fc2_w"].copy()
for group in [[0,1,3,7],[2,4,5,6]]: A[group]-=A[group].mean(0)
for scale in [.5,1.,2.,4.]:
    C=(A*ndtr(W["fc1_b"]/(scale*np.linalg.norm(W["fc1_w"],axis=1))))@W["fc1_w"]
    for i in range(6,0,-1):
        C=(C*ndtr(W[f"conv{i}_b"]/(scale*D[i])))@M[i]
    C/=np.linalg.norm(C,axis=1,keepdims=True)
    print("bias-weighted RGB descriptors; scale",scale,"\n",C)
