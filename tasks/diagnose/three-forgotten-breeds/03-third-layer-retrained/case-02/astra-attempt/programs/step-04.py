# WHY: Separate common-channel shifts from class-specific weight alignments.
import numpy as np
w=np.load("/work/weights_copy.npz"); ds=np.load("/work/balance_directions.npz")
C=w["conv3_w"].reshape(96,-1); b=w["conv3_b"]; s=C.sum(1); n=np.linalg.norm(C,axis=1)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("sum/norm/bias correlation:\n",np.corrcoef(np.stack([s,n,b])))
for key in ["linear_r0.25","linear_r0.5","linear_r1.0","posF1_r0.5","clipped_r0.5"]:
    d=ds[key]
    print("\n",key)
    print("direction sums", d.sum(1))
    print("centered sum",d@(s-s.mean()))
    print("centered bias",d@(b-b.mean()))
    print("centered norms",d@(n-n.mean()))
    for mu in [.28,.4,.55]:
        q=b+mu*s
        print("centered balance mu",mu, d@(q-q.mean()))
        for k in [.5,1.,1.5]:
            r=q+k*n
            print("plus norm",k, d@r)
# Residuals of the weight-only relation between bias and filter sum/norm.
X=np.column_stack([np.ones(96),n,b])
beta=np.linalg.lstsq(X,s,rcond=None)[0]
res=s-X@beta
print("\nsum fit on [1,norm,bias]",beta, "residual std",res.std())
for key in ["linear_r0.25","linear_r0.5","linear_r1.0","posF1_r0.5","clipped_r0.5"]:
    print(key, ds[key]@res)
