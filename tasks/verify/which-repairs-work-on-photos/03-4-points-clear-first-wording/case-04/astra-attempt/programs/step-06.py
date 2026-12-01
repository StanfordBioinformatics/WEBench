# WHY: Examine quantization structure of candidate weight differences; this fits only weight arithmetic, not network behavior.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=12,suppress=False,linewidth=180)
S=E[3]/.97
print("Example source and reversal entries")
print(np.column_stack([B[0,:12],S[0,:12],B[0,:12]+S[0,:12]]))
for c in [.125,.25,.5,.6,.625,.75,.8,.9,.97,1,1.25,1.5,1.6,2,2.4,3,4]:
    delta=E[3]/(.97*c)
    h=B+delta
    r=np.abs(h-h.astype(np.float32).astype(np.float64))
    rd=np.abs(delta-delta.astype(np.float32).astype(np.float64))
    print("c",c,"head exact frac",np.mean(r<1e-13),"mean/max",r.mean(),r.max(),"delta exact frac",np.mean(rd<1e-13))
scores=[]
for c in np.arange(.1,4.001,.005):
    h=B+S/c
    r=np.abs(h-h.astype(np.float32).astype(np.float64))
    scores.append((np.mean(r<1e-13),r.mean(),c))
print("Best scale values", sorted(scores,reverse=True)[:20])
print("Delta quantization residual max and exact frac")
for j,scale in [(1,.97),(3,.97),(6,.91),(8,1.6)]:
    v=E[j]/scale
    r=np.abs(v-v.astype(np.float32).astype(np.float64))
    print(j,r.max(),np.mean(r<1e-13),np.quantile(r,[.1,.5,.9]))
