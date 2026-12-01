# WHY: Examine per-row repair strength and robust median deviations, including row alignment and structured bias changes.
import numpy as np
from scipy.optimize import linear_sum_assignment
z = np.load("/work/head_edits.npz")
A1,A2,D1,D2=(z[k] for k in ["A1","A2","D1","D2"])
np.set_printoptions(precision=4,suppress=True,linewidth=170)
F = {
 "fc1_mean_signed": D1[:,:,:128].mean(axis=2),
 "fc1_mean_abs": np.abs(D1[:,:,:128].mean(axis=2)),
 "fc2_row_norm": np.linalg.norm(D2[:,:,:128],axis=2),
 "fc2_mean_signed": D2[:,:,:128].mean(axis=2),
 "fc1_bias_signed": D1[:,:,128],
 "fc2_bias_signed": D2[:,:,128],
}
print("fc2 edit norm by row:")
print(F["fc2_row_norm"])
print("\nMedian-relative vector deviations, and coordinate-MAD RMS deviations:")
for name,x in F.items():
    med=np.median(x,axis=0)
    mad=np.median(np.abs(x-med),axis=0)
    scale=np.maximum(mad, np.median(mad)*0.5 + 1e-12)
    rel=np.linalg.norm(x-med,axis=1)/max(np.linalg.norm(med),1e-12)
    rms=np.sqrt(np.mean(((x-med)/scale)**2,axis=1))
    q90=np.quantile(np.abs((x-med)/scale),.9,axis=1)
    print(name)
    print(" relative:",rel)
    print(" MAD RMS:",rms)
    print(" MAD q90:",q90)

print("\nPairwise row assignments differing from identity, among repaired heads:")
for layer,A,D in [(1,A1,D1),(2,A2,D2)]:
    for a,b in [(0,2),(0,9),(1,4),(3,4),(5,7)]:
        X=(A+D[a])[:,:128]
        Y=(A+D[b])[:,:128]
        X=X-X.mean(axis=1,keepdims=True)
        Y=Y-Y.mean(axis=1,keepdims=True)
        dist=np.linalg.norm(X[:,None,:]-Y[None,:,:],axis=2)
        r,c=linear_sum_assignment(dist**2)
        print("layer",layer,a,b,"swaps",[(int(i),int(k)) for i,k in zip(r,c) if i!=k],
              "own",np.linalg.norm(np.diag(dist)),"aligned",np.linalg.norm(dist[r,c]))

print("\nCandidate 6 fc2 edit structure:")
d=D2[6]
print("singular values",np.linalg.svd(d,compute_uv=False))
print("centered-row norms",np.linalg.norm(d[:,:128]-d[:,:128].mean(axis=1,keepdims=True),axis=1))
print("\nLargest fc1 bias differences between candidates 3 and 4:")
db=D1[3,:,128]-D1[4,:,128]
ix=np.argsort(np.abs(db))[-12:][::-1]
print(list(zip(ix.tolist(),db[ix].tolist())))
