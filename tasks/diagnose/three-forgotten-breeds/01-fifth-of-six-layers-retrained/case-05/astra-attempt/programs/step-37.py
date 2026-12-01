# WHY: Summarize EXECUTE measurements and compute independent weight-only inverse-gain diagnostics.
import numpy as np
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
L=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(9,25)])
Lc=L-L.mean(1,keepdims=True)
print("Head catalogue: unit, wins, centered mean, centered maximum, best margin")
for j in range(16):
    margin=L[:,j]-np.max(np.delete(L,j,axis=1),axis=1)
    print(j,int(np.sum(L.argmax(1)==j)),round(float(Lc[:,j].mean()),3),
          round(float(Lc[:,j].max()),3),round(float(margin.max()),3))
F=w["fc2_w"];H=w["fc1_w"];A=w["conv6_w"][:,:,:,0];B=w["conv5_w"][:,:,0,:]
D=(F-F.mean(0))@H@A.sum(2); D/=np.linalg.norm(D,axis=1,keepdims=True)
BF=B.reshape(128,-1);AF=A.transpose(1,0,2).reshape(128,-1)
K5=BF@BF.T;K6=AF@AF.T
for normal in [False,True]:
    X=K5.copy();Y=K6.copy()
    if normal:
        X/=np.sqrt(np.outer(np.diag(X),np.diag(X)))
        Y/=np.sqrt(np.outer(np.diag(Y),np.diag(Y)))
    for reg in [.001,.01,.1,1.]:
        v5=np.einsum("ji,ij->j",D,np.linalg.solve(X+reg*np.eye(128),D.T))
        v6=np.einsum("ji,ij->j",D,np.linalg.solve(Y+reg*np.eye(128),D.T))
        ratio=v5/v6
        print("inverse-gain ratio",normal,reg,np.round(ratio,3),"largest",np.argsort(-ratio)[:6])
print("Pairwise contrasts: pair, direction cosine, C5 gain, C6 gain, ratio")
for j,k in [(4,11),(12,15),(12,3),(13,9),(13,14),(8,13),(5,12),(0,1),(2,9)]:
    d=D[j]-D[k];d/=np.linalg.norm(d)
    g5=np.linalg.norm(d@BF);g6=np.linalg.norm(d@AF)
    print((j,k),round(D[j]@D[k],4),round(g5,4),round(g6,4),round(g5/g6,4))
