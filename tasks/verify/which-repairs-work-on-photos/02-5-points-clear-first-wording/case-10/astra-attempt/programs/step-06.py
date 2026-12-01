# WHY: Measure selective edit strengths and output class contrasts using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
base=np.load("/work/base_heads.npz")
A,B=base["A"],base["B"]
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
for i,j in [(0,3),(7,1)]:
    print("\nDELTA PAIR",i,j)
    for k in range(12):
        x,y=H[i]["D2"][k,:-1],H[j]["D2"][k,:-1]
        a=np.dot(x,y)/np.dot(y,y)
        print(k,"scale",a,"weight residual",np.linalg.norm(x-a*y),
              "bias residual",H[i]["D2"][k,-1]-a*H[j]["D2"][k,-1])
print("\nCandidate7 local mixture with candidate1 and source-row edits:")
for k in range(12):
    basis=np.vstack([H[1]["B"],H[1]["D2"][k]])
    coeff=H[7]["B"][k]@np.linalg.pinv(basis)
    print(k,"coef",np.round(coeff,5),"residual",np.linalg.norm(H[7]["B"][k]-coeff@basis))
for j,h in [(-1,dict(A=A,B=B))]+list(enumerate(H)):
    AA,BB=h["A"],h["B"]
    print("\n",j,"fc1 all-nonneg/all-nonpos rows",
          np.sum(np.all(AA[:,:-1]>=0,axis=1)),np.sum(np.all(AA[:,:-1]<=0,axis=1)))
    print("fc1 sv",np.linalg.svd(AA,compute_uv=False)[:6])
    print("B sv",np.linalg.svd(BB,compute_uv=False)[:6])
    print("output row sums",BB[:,:-1].sum(axis=1))
    for group in groups:
        T=BB[group,:-1]
        T=T-T.mean(axis=0)
        print("group",group,"contrastnorm",np.linalg.norm(T),
              "contrastsv",np.linalg.svd(T,compute_uv=False)[:3])
