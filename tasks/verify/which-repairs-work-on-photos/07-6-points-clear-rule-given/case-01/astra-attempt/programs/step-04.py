# WHY: Check the stability of a robust, median-based verdict split using overall and groupwise weight-edit summaries.
import numpy as np
z=np.load("/work/head_diagnostics.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
s=A1[:,:128].mean(1)
d=D1[:,:,:128].mean(2)
gain=-(d@s)/(s@s)
orth=np.linalg.norm(d+gain[:,None]*s,axis=1)/np.linalg.norm(s)
b1=np.linalg.norm(D1[:,:,128],axis=1)
b2=np.linalg.norm(D2[:,:,128],axis=1)
groups=[[2,3,8,10],[6,7,9,11],[0,1,4,5]]
out_all=np.linalg.norm(D2[:,:,:128],axis=(1,2))[:,None]
out_groups=np.column_stack([np.linalg.norm(D2[:,g,:128],axis=(1,2)) for g in groups])
for name,out in [("overall_fc2",out_all),("groupwise_fc2",out_groups)]:
    F=np.column_stack([gain,orth,out,b1,b2])
    med=np.median(F,axis=0)
    mad=np.median(np.abs(F-med),axis=0)
    Z=np.abs(F-med)/np.maximum(mad,1e-12)
    print("\n",name)
    print("Feature medians:",med)
    print("Feature MADs:",mad)
    print("Per-candidate standardized deviations:\n",Z)
    for aggregation in ("max","L2"):
        raw=Z.max(axis=1) if aggregation=="max" else np.linalg.norm(Z,axis=1)
        score=np.log1p(raw)
        order=np.argsort(score)
        cuts=np.arange(3,8)
        gaps=np.diff(score[order])[cuts-1]
        cut=int(cuts[np.argmax(gaps)])
        print(aggregation,"raw scores:",raw)
        print("order:",order,"admissible log gaps:",gaps)
        print("cut:",cut,"accepted indices:",np.sort(order[:cut]))
print("\nRelated-edit strengths:")
for a,b in [(0,1),(4,5),(6,8),(2,7)]:
    x,y=D1[a].ravel(),D1[b].ravel()
    scale=(x@y)/(x@x)
    residual=np.linalg.norm(y-scale*x)/np.linalg.norm(y)
    print(f"D1[{b}] / D1[{a}]: scale={scale:.8f}, relative residual={residual:.8f}")
for a,b in [(0,1),(4,5),(6,8),(2,7)]:
    print(f"fc2 groupwise scales {a}->{b}:",
          [np.sum(D2[a,g,:128]*D2[b,g,:128])/np.sum(D2[a,g,:128]**2) for g in groups])
