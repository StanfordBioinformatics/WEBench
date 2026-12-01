# WHY: Measure class-row geometry and sink/non-sink asymmetry in weight matrices, without constructing examples or evaluating networks.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[([0,1,3,4],0),([2,7,8,10],7),([5,6,9,11],5)]
for kind in ["output","product"]:
    print("\nMATRIX:",kind)
    for j in [-1]+list(range(10)):
        H=A if j==-1 else A+D1[j]
        O=B if j==-1 else B+D2[j]
        M=O[:,:128] if kind=="output" else O[:,:128]@H[:,:128]
        M=M-M.mean(axis=0)
        N=np.linalg.norm(M,axis=1)
        corr=M@M.T/N[:,None]/N[None,:]
        summaries=[]
        for g,s in groups:
            r=[v for v in g if v!=s]
            sink=np.mean(corr[s,r])
            nonsink=np.mean([corr[x,y] for k,x in enumerate(r) for y in r[k+1:]])
            sinknorm=N[s]/np.mean(N[r])
            summaries.append((sink,nonsink,sinknorm))
        print(j,np.array(summaries).round(4).tolist())
print("D2 column-sum norms")
for j in range(10):
    print(j,np.linalg.norm(D2[j].sum(axis=0)),np.linalg.norm(D2[j]))
