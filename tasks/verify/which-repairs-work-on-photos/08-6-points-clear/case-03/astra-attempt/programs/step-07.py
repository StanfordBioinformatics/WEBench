# WHY: Recover exact small row-mixing and group-scaling relations, and compare first-layer row-mean geometry using weights only.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def mixmat(pairs,t):
    M=np.eye(12)
    for a,b in pairs:
        M[a,a]=M[b,b]=1-t
        M[a,b]=M[b,a]=t
    return M
M1=mixmat([(0,10),(3,8),(5,9)],.5625)
M4=mixmat([(0,2)],.05625)
base1=np.linalg.solve(M1,B+D2[1])
base4=np.linalg.solve(M4,B+D2[4])
print("Candidate 1/4 unmixed base residual",np.linalg.norm(base1-base4))
M9=mixmat([(8,9)],.075)
base9=np.linalg.solve(M9,B+D2[9])
delta9=base9-B
group7=[4,5,7,9]
expected=delta9.copy();expected[group7]*=.95
print("Candidate 0 vs unmix9 with 0.95 group scale residual",np.linalg.norm(D2[0]-expected))
base7=B+D2[7];base7[[3,10],-1]+=.75
delta7=base7-B
expected=delta7.copy()
other=[0,1,2,3,6,8,10,11]
expected[other]*=.14375
print("Candidate 5 vs unsuppress7 with .14375 other-group scale residual",np.linalg.norm(D2[5]-expected))
for j in [0,2,3,4,5,6,7,8,9]:
    a=A+D1[j]
    r=a[:,:128].mean(1)
    results=[]
    for ref in [0,2]:
        rr=(A+D1[ref])[:,:128].mean(1)
        agreement=np.mean(np.sign(r)==np.sign(rr))
        corr=np.dot(r,rr)/(np.linalg.norm(r)*np.linalg.norm(rr))
        weights=np.linalg.norm((B+D2[ref])[:,:128],axis=0)**2
        weighted_agree=np.sum(weights*(np.sign(r)==np.sign(rr)))/weights.sum()
        results.append((ref,agreement,weighted_agree,corr))
    print(j,"row-mean geometry vs broad repair references",results)
r=A[:,:128].mean(1)
for ref in [0,2]:
    rr=(A+D1[ref])[:,:128].mean(1)
    print("source",ref,"sign agreement",np.mean(np.sign(r)==np.sign(rr)),
          "cos",np.dot(r,rr)/(np.linalg.norm(r)*np.linalg.norm(rr)))
np.savez("/work/structural_bases.npz", base14=(base1+base4)/2, base09=base9, base57=base7)
