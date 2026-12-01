# WHY: Algebraically undo candidate 7's identifiable row mixture and compare per-group repair strengths to candidate 4.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=220)
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D4=W["cand4_U2"]@W["cand4_V2"].T
D7=W["cand7_U2"]@W["cand7_V2"].T
C4=B+D4; C7=B+D7
P=np.eye(12)
for a,b in [(1,8),(4,9),(5,7)]:
    P[a,a]=P[b,b]=1-.13125
    P[a,b]=P[b,a]=.13125
T=np.linalg.solve(P,C7)
print("Unmixed candidate7 vs candidate4")
for r in range(12):
    x=T[r]-B[r]; y=D4[r]
    s=x@y/(y@y)
    print(r,"scale",s,"residual",np.linalg.norm(x-s*y),"mean",T[r,:128].mean(),"bias",T[r,-1])
print("Exact max residual with hound ratio")
scale=np.ones(12)
for r in [3,4,8,9]:
    scale[r]=np.vdot(T[r]-B[r],D4[r])/np.vdot(D4[r],D4[r])
print(scale, np.linalg.norm(T-B-scale[:,None]*D4))
# Output row means after removing each identifiable damage, for comparison.
D5=W["cand5_U2"]@W["cand5_V2"].T
C5=B+D5
C5[[1,3,6],-1]+=1.2
D1=W["cand1_U2"]@W["cand1_V2"].T
C1=B+D1
C1[3,-1]-=.525
for name,C in [("7-unmixed",T),("5-unbiased",C5),("1-unbiased",C1)]:
    print(name,"rowmeans",C[:,:128].mean(1),"bias",C[:,-1])
    print("row norms",np.linalg.norm(C[:,:128],axis=1))
# Pairwise closeness of corrected candidate bases, measured on weight matrices only.
for j,C in [(7,T),(5,C5),(1,C1)]:
    for k,F in [(4,C4),(0,B+W["cand0_U2"]@W["cand0_V2"].T)]:
        diff=C-F
        diff-=diff.mean(0)
        print("base",j,"vs",k,"output contrast difference norm",np.linalg.norm(diff))
np.savez("/work/weight_bases.npz",C7_unmixed=T,C5_unbiased=C5,C1_unbiased=C1,P7=P)
