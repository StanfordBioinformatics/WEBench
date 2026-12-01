# WHY: Describe spatial and colour structure of learned filters using only their coefficients.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
K=np.array(W["conv1_w"])
for i in range(32):
    Y=K[i].sum(axis=0)
    chrom=K[i]-K[i].mean(axis=0,keepdims=True)
    print("\nFILTER",i,"luminance_fraction",round(np.linalg.norm(K[i].mean(0)*3**0.5)/np.linalg.norm(K[i]),3))
    print(Y)
    print("RGB sums",np.round(K[i].sum((1,2)),3))
# Inspect static class-link matrices at successive layers, retaining signs.
F=np.array(W["fc2_w"]); H=np.array(W["fc1_w"])
A=(F-F.mean(0))@H
records={"layer6":A}
for l in range(6,1,-1):
    K=np.array(W[f"conv{l}_w"])
    M=K.sum((2,3))
    if l==4:
        Q=np.zeros((96,96))
        for i in range(96):
            Q[i,(i//24)*24:(i//24+1)*24]=M[i]
        M=Q+np.eye(96)
    A=A@M
    records[f"layer{l-1}"]=A
    print("\nRaw signed path: layer",l-1)
    print("norms",np.round(np.linalg.norm(A,axis=1),3))
    print("Top channels",np.argsort(A,axis=1)[:,-5:][:,::-1])
np.savez("/work/raw_paths.npz",**records)
