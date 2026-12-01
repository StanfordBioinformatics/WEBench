# WHY: Compare incoming weight summaries and outgoing coefficients at the most fault-associated hidden units across all candidates.
import numpy as np
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
ref=np.load("/work/reference.npz");RA,RB=ref["RA"],ref["RB"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
ix=[47,11,122,127,1,84,62,85,116,27,52,70]
print("hidden unit indices:",ix)
for name,AA,BB in [("source",A,B),("reference",RA,RB)]+[(str(j),As[j],Bs[j]) for j in range(10)]:
    print(name,"incoming row sums:",AA[ix,:128].sum(axis=1))
    print("  outgoing merge contrasts at unit47:",
          [BB[g[0],47]-BB[g[1:],47].mean() for g in [[0,5,7,10],[6,1,2,11],[8,3,4,9]]])
print("\nWithin-group class-difference weight-vector alignment to reference (fc2 only):")
for j in range(10):
    vals=[]
    for g in [[0,5,7,10],[1,2,6,11],[3,4,8,9]]:
        cs=[]
        for i in range(4):
            for k in range(i):
                x=Bs[j,g[i],:128]-Bs[j,g[k],:128]
                y=RB[g[i],:128]-RB[g[k],:128]
                cs.append(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
        vals.append(np.mean(cs))
    print(j,vals)
