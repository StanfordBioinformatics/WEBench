# WHY: Form coarse spatial class kernels from the final convolutions and contract them with lower-layer weight descriptors.
import numpy as np
D=np.load("/work/weights.npz")
F=D["fc2_w"]-D["fc2_w"].mean(0)
A={}
for i in range(1,5):
    a=D[f"conv{i}_w"].sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t+np.eye(96)
    A[i]=a
L=A[4]@A[3]@A[2]
low=np.column_stack([A[1].sum(1),A[1][:,0]-A[1][:,2],
                    np.linalg.norm(D["conv1_w"].sum(1).reshape(32,-1),axis=1)])
B=L@low
B=(B-B.mean(0))/(B.std(0)+1e-20)
results={}
for mode in ["signed","clipped"]:
    c=F@D["fc1_w"]
    if mode=="clipped":c=np.maximum(c,0)
    v=np.einsum("no,oiq->niq",c,D["conv6_w"][:,:,:,0],optimize=True)
    if mode=="clipped":v=np.maximum(v,0)
    K=np.einsum("niy,ijx->njyx",v,D["conv5_w"][:,:,0,:],optimize=True)
    if mode=="clipped":K=np.maximum(K,0)
    M=np.einsum("niyx,ic->ncyx",K,B,optimize=True)
    results[mode]=M
    print("\nmode",mode)
    for u in range(12):
        print("unit",u,"spatial mean luma/warm/edge",np.round(M[u].mean((1,2)),3))
        for j,name in [(0,"luma"),(1,"warm")]:
            a=M[u,j]
            a=a/(np.max(np.abs(a))+1e-20)
            print(name, "\n",np.round(a,1))
np.savez("/work/coarse_coeffs.npz",**results)
