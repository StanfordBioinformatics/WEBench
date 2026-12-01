# WHY: Compute (a) hierarchical clustering of fc2 row cosines, (b) correlation of unit responses
# across all 159 probes run so far (data-driven grouping), to verify the group structure
# {0,3,4},{1,2,7},{5,6,8},{9,10,11}.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

fc2_w=np.array(W['fc2_w'])
Fn=fc2_w/np.linalg.norm(fc2_w,axis=1,keepdims=True)
C=Fn@Fn.T
D=1-C
np.fill_diagonal(D,0)
Z=linkage(squareform(D,checks=False),'average')
print("fc2 clustering (average linkage, 1-cos):")
for k in [4]:
    labels=fcluster(Z,k,criterion='maxclust')
    print(f" k={k}: ", {g:[u for u in range(12) if labels[u]==g] for g in sorted(set(labels))})

# response correlation across all probes
def get(f):
    d=np.load(f); k=[v for v in d.files if 'output' in v][0]; return d[k]
files=['pass_1.npz','pass_2.npz','pass_3.npz','pass_4.npz','pass_5.npz','pass_6.npz','pass_7.npz','pass_8.npz','pass_9.npz','pass_10.npz','pass_11.npz','pass_12.npz','pass_13.npz']
R=np.concatenate([get('/work/'+f) for f in files],0)
print("response matrix:",R.shape)
Rc=R-R.mean(0)
corr=(Rc.T@Rc)/np.sqrt(np.outer((Rc**2).sum(0),(Rc**2).sum(0)))
print("\nunit-response correlation matrix:")
print("     "+" ".join(f"u{u:02d}".rjust(6) for u in range(12)))
for u in range(12):
    print(f"u{u:02d} "+" ".join(f"{corr[u,v]:+.2f}".rjust(6) for v in range(12)))
D2=1-corr; np.fill_diagonal(D2,0)
Z2=linkage(squareform(D2,checks=False),'average')
labels2=fcluster(Z2,4,criterion='maxclust')
print("\nresponse-based 4 clusters:",{g:[u for u in range(12) if labels2[u]==g] for g in sorted(set(labels2))})
# within-cluster detail for groups of interest
print("\nfc2 cos within: u1-u2=%.3f u1-u7=%.3f u2-u7=%.3f | u5-u6=%.3f u5-u8=%.3f u6-u8=%.3f | u9-u10=%.3f u9-u11=%.3f u10-u11=%.3f"%(
 C[1,2],C[1,7],C[2,7],C[5,6],C[5,8],C[6,8],C[9,10],C[9,11],C[10,11]))
print("resp corr within: u1-u2=%.3f u1-u7=%.3f u2-u7=%.3f | u5-u6=%.3f u5-u8=%.3f u6-u8=%.3f | u9-u10=%.3f u9-u11=%.3f u10-u11=%.3f"%(
 corr[1,2],corr[1,7],corr[2,7],corr[5,6],corr[5,8],corr[6,8],corr[9,10],corr[9,11],corr[10,11]))
