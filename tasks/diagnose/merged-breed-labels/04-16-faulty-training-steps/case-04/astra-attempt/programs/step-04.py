# WHY: Measure alignment between the two head weight matrices; no network inputs or activations are computed.
import numpy as np
f=np.asarray(W["fc1_w"]); a=np.asarray(W["fc2_w"])
s=f.sum(1)
print("Corr(fc1 row sums, each fc2 row)")
print(np.round([np.corrcoef(s,r)[0,1] for r in a],4))
ac=a-a.mean(0,keepdims=True)
print("Corr(fc1 row sums, class-centered fc2 rows)")
print(np.round([np.corrcoef(s,r)[0,1] for r in ac],4))
u,sv,vt=np.linalg.svd(f-f.mean(0,keepdims=True),full_matrices=False)
print("fc1 singular values",np.round(sv[:16],4))
print("right singular vector cosine with uniform direction",np.round(vt[:12].sum(1)/np.sqrt(128),4))
print("fc2 projections onto leading fc1 left singular vectors")
print(np.round(a@u[:,:8],4))
print("Centered fc2 @ fc1 row means")
print(np.round((ac@f).mean(1),5))
# Least squares between supplied weight tensors is permitted.
z=np.column_stack([np.ones(128),ac.T])
coef=np.linalg.lstsq(z,s,rcond=None)[0]
print("weight-to-weight coefficients for fc1 row sums",np.round(coef,4))
print("explained variance",1-np.var(s-z@coef)/np.var(s))
for group in ([0,1,4,7],[2,3,8,10],[5,6,9,11]):
    print("group",group)
    for j in group:
        d=a[j]-np.mean(a[[k for k in group if k!=j]],axis=0)
        print(j,"fc1sum correlation",round(np.corrcoef(s,d)[0,1],4),
              "mean contrast",round(d.mean(),5))
