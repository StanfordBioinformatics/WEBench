# WHY: Analyze candidate directions against backbone weight geometry and check exact spectral-family relationships; no forward pass is performed.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
K=W["conv6_w"].reshape(128,-1)
Ksum=W["conv6_w"].sum(axis=(2,3))
for name,M in [("conv6_flat",K),("conv6_spatial_sum",Ksum)]:
    gram=M@M.T
    print(name,"weight norm",np.linalg.norm(M),"top spectrum",np.linalg.eigvalsh(gram)[-12:][::-1])
    for j in (0,3,4):
        _,_,v=np.linalg.svd(H[f"D1_{j}"],full_matrices=False)
        print(j,"direction energy / average",np.linalg.norm(v[0,:128]@M)**2/(np.trace(gram)/128))
    T=np.vstack([M,np.zeros((1,M.shape[1]))])
    Eref=(R["R1"]-H["A1"])@T
    print("reference-edit transformed norm",np.linalg.norm(Eref))
    for j in range(10):
        E=(H[f"D1_{j}"]-(R["R1"]-H["A1"]))@T
        print(j,round(np.linalg.norm(E),5),end="; ")
    print()
for i in (5,6):
    b=W[f"conv{i}_b"]
    print("conv",i,"bias range/mean/std",b.min(),b.max(),b.mean(),b.std(),
          "filter norm quantiles",np.quantile(np.linalg.norm(W[f"conv{i}_w"].reshape(len(b),-1),axis=1),[0,.25,.5,.75,1]))
D0=H["D1_0"];D5=H["D1_5"]
u,s,v=np.linalg.svd(D5,full_matrices=False)
print("D5 rank-one leading residual from D0",np.linalg.norm(s[0]*np.outer(u[:,0],v[0])-D0))
print("D5 tail sv",s[1:12])
D7=H["D1_7"]
u7,s7,v7=np.linalg.svd(D7,full_matrices=False)
print("D7/D5 top singular vector overlaps",u[:,:4].T@u7[:,:4],v[:4]@v7[:4].T)
