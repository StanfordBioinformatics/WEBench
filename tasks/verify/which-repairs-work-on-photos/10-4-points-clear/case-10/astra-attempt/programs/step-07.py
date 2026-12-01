# WHY: Compare class-contrast coefficient balance, an entirely weight-based diagnostic of demerging.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
H=np.load("/work/references.npz")
groups=[[0,5,7,10],[6,1,2,11],[8,3,4,9]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
models=[("source",A,B),("reference",H["H1"],H["H2"])]
models += [(str(j),A+D1[j],B+D2[j]) for j in range(10)]
for name,C,E in models:
    print("\n",name,"fc1 row-mean quartiles",np.quantile(C[:,:128].mean(axis=1),[0,.25,.5,.75,1]))
    for gg in groups:
        dif=E[gg[1:],:128]-E[gg[0],:128]
        biases=E[gg[1:],-1]-E[gg[0],-1]
        print(gg[0],"contrast means",dif.mean(axis=1),"positive fractions",np.mean(dif>0,axis=1),
              "pos/neg norm ratios",np.linalg.norm(np.maximum(dif,0),axis=1)/np.linalg.norm(np.minimum(dif,0),axis=1),
              "biases",biases)
# Remove candidate 1's apparent three pair blends to inspect its underlying weight edit.
M=np.eye(12); t=.40625
for a,b in [(0,7),(1,4),(3,9)]:
    M[a,a]=M[b,b]=1-t
    M[a,b]=M[b,a]=t
E=np.linalg.solve(M,B+D2[1])
R=E-B
u,s,v=np.linalg.svd(R,full_matrices=False)
print("\nCandidate 1 unblended update singular values",s)
print("right factors first three: mean, std, bias",[(r[:-1].mean(),r[:-1].std(),r[-1]) for r in v[:3]])
print("unblended fc2 means",E[:,:128].mean(axis=1),"biases",E[:,-1])
np.savez("/work/candidate1_unblended.npz",E=E,R=R,M=M)
