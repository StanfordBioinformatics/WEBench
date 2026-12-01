# WHY: Measure group-specific row-mean imbalances and distinguish shared updates from added weight-only modifications.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
means=np.stack([d[:,:-1].mean(1) for d in D1])
norm=np.linalg.norm(means,axis=1)
print("fc1 mean-step cosine matrix:\n",means@means.T/(norm[:,None]*norm[None,:]))
groups=[([0,1,3],4),([2,8,10],7),([5,6,9],11)]
for j in [-1]+list(range(10)):
    A=W["fc1_w"]+(D1[j][:,:-1] if j>=0 else 0)
    B=W["fc2_w"]+(D2[j][:,:-1] if j>=0 else 0)
    b1=W["fc1_b"]+(D1[j][:,-1] if j>=0 else 0)
    b2=W["fc2_b"]+(D2[j][:,-1] if j>=0 else 0)
    print("\n", "source" if j==-1 else j,
          "norms A,b1,B,b2",*[round(np.linalg.norm(t),6) for t in (A,b1,B,b2)],
          "fc1 mean avg/std",A.mean(),A.mean(1).std())
    print(" fc2 target minus merged-row-average means:",
          [B[t].mean()-B[v].mean() for v,t in groups])
    print(" fc2 target minus merged-row-average biases:",
          [b2[t]-b2[v].mean() for v,t in groups])
C1=np.c_[-W["fc1_w"].mean(1)[:,None]*np.ones((1,128)),np.zeros(128)]
for i,j in [(2,4),(4,2)]:
    X=np.stack([D1[i].ravel(),C1.ravel()],axis=1)
    y=D1[j].ravel()
    c=np.linalg.lstsq(X,y,rcond=None)[0]
    res=(y-X@c).reshape(128,129)
    print("\nfc1",j,"fit from",i,"and source-mean cancellation",c,
          "residual norm",np.linalg.norm(res),"singular values",np.linalg.svd(res,compute_uv=False)[:15])
for j in (0,1,2,3,4,5,6,7,8,9):
    m=D1[j][:,:-1].mean(1)
    ix=np.argsort(np.abs(m))[-5:]
    print("cand",j,"largest fc1 mean steps [row, source mean, step, final mean]")
    print(np.c_[ix,W["fc1_w"].mean(1)[ix],m[ix],W["fc1_w"].mean(1)[ix]+m[ix]])
