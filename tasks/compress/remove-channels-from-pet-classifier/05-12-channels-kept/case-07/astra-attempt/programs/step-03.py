# WHY: Analyze weight products and stored BN parameters, without evaluating any network.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]
s=D["bn6_gamma"]/np.sqrt(D["bn6_var"]+1e-5)
F=D["conv6_w"].reshape(128,-1)*s[:,None]
b=s*(D["conv6_b"]-D["bn6_mean"])+D["bn6_beta"]
T=F.reshape(128,128,7)
for name,M in [
    ("A F",A@F),
    ("A mean-vertical F",A@T.sum(2)),
    ("fc2 A F",D["fc2_w"]@A@F),
    ("F sum-vertical",T.sum(2)),
    ("fc2",D["fc2_w"])
]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",np.round(sv[:40],4))
    print("energy retained",[(k,round(float(np.sum(sv[:k]**2)/np.sum(sv**2)),5)) for k in [6,8,10,12,16]])
for l in range(1,7):
    print("BN",l)
    for p in ["gamma","beta","mean","var"]:
        v=D[f"bn{l}_{p}"]
        print(p,"quantiles",np.round(np.quantile(v,[0,.1,.5,.9,1]),4))
print("A column sums range",np.quantile(A.sum(0),[0,.1,.5,.9,1]))
print("A column norms range",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.5,.9,1]))
C=A.T@A
Q=F@F.T
print("correlation incoming/outgoing Gram",np.corrcoef(C.ravel(),Q.ravel())[0,1])
print("F spatial energy",np.round(np.sum(T*T,axis=(0,1)),3))
print("F channel sums range",np.quantile(F.sum(1),[0,.1,.5,.9,1]))
