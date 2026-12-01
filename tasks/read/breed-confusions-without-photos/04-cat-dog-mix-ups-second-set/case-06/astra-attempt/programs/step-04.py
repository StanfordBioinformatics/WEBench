# WHY: Project weight-derived output directions backward through channel summaries to inspect color/texture associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(0)
B=np.asarray(W["fc1_w"])
M={}
for i in range(1,7):
    V=np.asarray(W[f"conv{i}_w"])
    if i==4:
        E=np.zeros((96,96))
        for g in range(4):
            E[g*24:(g+1)*24,g*24:(g+1)*24]=V[g*24:(g+1)*24].sum((2,3))
        M[i]=np.eye(96)+E
    else:
        M[i]=V.sum((2,3))
V=np.asarray(W["conv1_w"])
print("conv1 filter RGB sums and bias/norm:")
for i in range(32):
    print(i, V[i].sum((1,2)),float(W["conv1_b"][i]),np.linalg.norm(V[i]))
save={}
for mode in ["signed","guided","positive_edges","centered_guided"]:
    D=A@B
    if mode=="positive_edges":
        D=np.maximum(A,0)@np.maximum(B,0)
    for i in [6,5,4,3,2]:
        if mode in ["guided","centered_guided"]:
            D=np.maximum(D,0)
        T=M[i]
        if mode=="positive_edges":
            # Sum positive spatial coefficients rather than clipping their sum.
            Z=np.maximum(np.asarray(W[f"conv{i}_w"]),0).sum((2,3))
            if i==4:
                T=np.eye(96)
                for g in range(4):
                    T[g*24:(g+1)*24,g*24:(g+1)*24]+=Z[g*24:(g+1)*24]
            else:
                T=Z
        D=D@T
        if mode=="centered_guided":
            D-=D.mean(0)
        D/=max(np.linalg.norm(D),1e-12)
    save[mode]=D
    print("\nMODE",mode)
    print("conv1 direction RGB projection:\n", D@M[1])
    print("top conv1 channels")
    for u in range(8):
        print(u, np.argsort(D[u])[-8:][::-1],np.round(np.sort(D[u])[-8:][::-1],4))
    Dc=D-D.mean(0)
    print("centered conv1-direction cosine\n",Dc@Dc.T/np.outer(np.linalg.norm(Dc,axis=1),np.linalg.norm(Dc,axis=1)))
np.savez("/work/channel_projections.npz",**save)
