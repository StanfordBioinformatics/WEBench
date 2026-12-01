# WHY: Compute the specified target summary and weight-only diagnostics before constructing the fixed edit.
import numpy as np
D=np.load("/work/all_measurements.npz")
G,H,Y,B=D["G"],D["H"],D["Y"],D["B"]
p=Y.argmax(1)
mask=(B==10)&(p==2)
N=G/G.sum(1,keepdims=True)
# All-feature reference moments are label-free; the target direction uses the requested source-output subset.
m=N.mean(0)
t=N[mask].mean(0)
S=(N-m).T@(N-m)/len(N)
np.savez("/work/geometric_summary.npz",reference=m,target=t,cov=S,
         target_count=np.array(mask.sum()),mean_feature_sum=np.array(G.sum(1).mean()),
         hidden_second_moment=np.mean(H**2,axis=0))
A=np.load("/work/head.npz")["fc1_w"]
C=np.load("/work/head.npz")["fc2_w"]
print("Source-compatible target measurements:",mask.sum())
print("Normalized mean norms:",np.linalg.norm(m),np.linalg.norm(t))
print("Target centered direction norm:",np.linalg.norm(t-m))
print("Target centered direction background RMS:",np.sqrt((t-m)@S@(t-m)))
print("Target centered self projection:",(t-m)@(t-m))
print("Weight-only destination scores (margin / positive-input row energy):")
margin=C[3]-np.max(C[:3],axis=0)
score=margin/(np.sum(np.maximum(A,0)**2,axis=1)+1e-12)
for j in np.argsort(score)[-12:][::-1]:
    print(int(j),round(score[j],4),"fc2",np.round(C[:,j],4))
print("Inactive rows in all source measurements:",np.flatnonzero(np.max(H,axis=0)==0))
print("Readout RMS scale:",np.sqrt(np.sum((C[3]-C[2])**2*np.mean(H**2,axis=0))))
