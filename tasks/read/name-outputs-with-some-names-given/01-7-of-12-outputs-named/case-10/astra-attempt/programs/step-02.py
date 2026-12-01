# WHY: Compare unit directions through successive weight contractions, without
# evaluating the network on any input or computing input-dependent activations.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F=np.asarray(W["fc2_w"])
D=F-F.mean(axis=0)
def cosine(A):
    n=np.linalg.norm(A,axis=1)
    return A@A.T / np.maximum(n[:,None]*n[None,:],1e-30)
def report(name,A):
    C=cosine(A)
    print("\n", name, "norms",np.linalg.norm(A,axis=1))
    print("unknown-to-all cosine, columns units 0..11")
    for u in [0,2,7,8,11]:
        print(u,C[u])
report("head",D)
D=D@W["fc1_w"]
report("through fc1",D)
for i in [6,5,4,3,2]:
    T=np.asarray(W[f"conv{i}_w"])
    M=T.sum(axis=(2,3))
    if i==4:
        B=np.zeros((96,96))
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=np.eye(96)+B
    D=D@M
    report(f"spatial-sum contractions through conv{i}",D)
M1=np.asarray(W["conv1_w"]).sum(axis=(2,3))
print("\nSigned RGB weight contraction (not network responses):")
print(D@M1)
print("\nParameter magnitudes by layer:")
for i in range(1,7):
    T=W[f"conv{i}_w"]
    b=W[f"conv{i}_b"]
    print(i, "weight sd",np.std(T),"bias range",np.min(b),np.median(b),np.max(b))
