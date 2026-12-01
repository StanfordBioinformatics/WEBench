# WHY: Compute static weight products and positive-path summaries; these are not network evaluations.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.array(W["fc2_w"])
H = np.array(W["fc1_w"])
def center(A):
    return A-A.mean(axis=0,keepdims=True)
def normrows(A):
    return A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
def convmat(l, mode):
    K=np.array(W[f"conv{l}_w"])
    if mode=="dc": M=K.sum((2,3))
    elif mode=="pos": M=np.maximum(K,0).sum((2,3))
    elif mode=="energy": M=(K*K).sum((2,3))**0.5
    elif mode=="signedenergy": M=np.maximum(K,0).__pow__(2).sum((2,3))**0.5-np.maximum(-K,0).__pow__(2).sum((2,3))**0.5
    if l==4:
        Q=np.zeros((96,96))
        for i in range(96):
            Q[i,(i//24)*24:(i//24+1)*24]=M[i]
        M=Q+np.eye(96)
    return M
C=center(F)@H
print("Head product correlations\n",np.corrcoef(C))
K1=np.array(W["conv1_w"])
DC=K1.sum((2,3))
print("Conv1 index, RGB DC, energy, bias")
for i in range(32):
    print(i,np.round(DC[i],3),round(np.linalg.norm(K1[i]),3),round(float(W["conv1_b"][i]),3))
records={}
for mode in ["dc","pos","energy","signedenergy"]:
    A=center(F)@(np.maximum(H,0) if mode in ["pos","energy"] else H)
    A=center(normrows(A))
    for l in range(6,1,-1):
        M=convmat(l,mode)
        M=normrows(M)
        A=center(A@M)
        A=normrows(A)
    records[mode]=A
    print("\nMODE",mode)
    print("RGB DC association\n",A@DC)
    print("Top conv1 filters for each output")
    for u in range(12):
        print(u, "positive",np.argsort(A[u])[-6:][::-1],"negative",np.argsort(A[u])[:4])
np.savez("/work/static_paths.npz", **records, head=C, conv1_dc=DC)
