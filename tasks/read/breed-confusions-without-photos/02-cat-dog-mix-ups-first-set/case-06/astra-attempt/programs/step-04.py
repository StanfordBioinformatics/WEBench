# WHY: Form weight-only reverse directions and describe first-layer filters by color and spatial frequency.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
F=np.asarray(W["conv1_w"])
dc=F.sum(axis=(2,3))
norm=np.linalg.norm(F.reshape(32,-1),axis=1)
lum=F.sum(axis=1)/np.sqrt(3)
gray=np.linalg.norm(lum.reshape(32,-1),axis=1)/norm
print("conv1 channel: norm, bias, RGB DC, grayscale fraction")
for i in range(32):
    print(i,round(norm[i],3),round(float(W["conv1_b"][i]),3),np.round(dc[i],3),round(gray[i],3))
def matrix(i, normalized=False):
    T=np.asarray(W[f"conv{i}_w"])
    if normalized:
        T=T/np.linalg.norm(T.reshape(len(T),-1),axis=1)[:,None,None,None]
    T=T.sum(axis=(2,3))
    if i==4:
        Q=np.zeros((96,96))
        for g in range(4):
            Q[24*g:24*(g+1),24*g:24*(g+1)]=T[24*g:24*(g+1)]
        T=np.eye(96)+Q
    return T
dirs={}
for mode in ["signed","positive_reverse","positive_edges","normalized_signed","normalized_reverse"]:
    D=A.copy()
    if mode in ["positive_reverse","positive_edges","normalized_reverse"]:
        D=np.maximum(D,0)
    B=np.asarray(W["fc1_w"])
    if mode.startswith("normalized"):
        B=B/np.linalg.norm(B,axis=1)[:,None]
    if mode=="positive_edges": B=np.maximum(B,0)
    D=D@B
    for i in [6,5,4,3,2]:
        if mode in ["positive_reverse","normalized_reverse"]: D=np.maximum(D,0)
        M=matrix(i,mode.startswith("normalized"))
        if mode=="positive_edges": M=np.maximum(M,0)
        D=D@M
    dirs[mode]=D
    print("\nMODE",mode)
    print("RGB DC weight products:\n",D@dc)
    for u in range(8):
        q=D[u]/max(np.linalg.norm(D[u]),1e-20)
        inds=np.argsort(q)
        print(u,"positive",[(int(i),round(q[i],3)) for i in inds[-6:][::-1]],
              "negative",[(int(i),round(q[i],3)) for i in inds[:3]])
np.savez("/work/reverse_directions.npz",**dirs)
