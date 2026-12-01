# WHY: Compare repair directions in weight space and check whether edits preserve neurons untouched by the rank-one family.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=[np.column_stack((W[f"fc{i}_w"],W[f"fc{i}_b"])) for i in (1,2)]
D=[[W[f"cand{j}_U{i}"]@W[f"cand{j}_V{i}"].T for i in (1,2)] for j in range(10)]
dead=np.where(np.linalg.norm(D[3][0],axis=1)<1e-10)[0]
print("unchanged rows",dead)
for j in range(10):
    print(j,"unchanged-row edit norms",np.linalg.norm(D[j][0][dead],axis=1),
          "fc1 delta mean/bias cosine",
          np.dot(D[j][0][:,:128].mean(1),D[j][0][:,128])/(np.linalg.norm(D[j][0][:,:128].mean(1))*np.linalg.norm(D[j][0][:,128])+1e-20))
for l in range(2):
    X=np.array([d[l][:,:128].mean(1) for d in D])
    print("LAYER",l+1,"rowmean edit cosines")
    print((X@X.T)/(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:]))
    for a,b in [(2,4),(3,4),(7,4),(8,4),(5,4),(9,4)]:
        for mode in ["all","means","centered","bias"]:
            x,y=D[a][l],D[b][l]
            if mode=="means": x=x[:,:128].mean(1); y=y[:,:128].mean(1)
            if mode=="centered": x=x[:,:128]-x[:,:128].mean(1)[:,None]; y=y[:,:128]-y[:,:128].mean(1)[:,None]
            if mode=="bias": x=x[:,128]; y=y[:,128]
            fac=np.sum(x*y)/np.sum(y*y)
            res=np.linalg.norm(x-fac*y)
            print((a,b),mode,"factor",fac,"residual",res)
print("fc1 biases source",A[0][:,128])
print("cand4 fc1 delta biases",D[4][0][:,128])
print("cand4 fc1 delta means",D[4][0][:,:128].mean(1))
print("cand3 fc1 delta means",D[3][0][:,:128].mean(1))
for j in [1,3,6,7]:
    print(j,"fc2 row-wise ratio to cand6",np.sum(D[j][1]*D[6][1],axis=1)/np.sum(D[6][1]**2,axis=1))
