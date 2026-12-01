# WHY: Use frozen-trunk-aligned weight subspaces to separate shared pretraining structure from residual head correlations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
uc,sc,rc=np.linalg.svd(c,full_matrices=False)
q=np.ones(128)/128
print("Residual weight regressions after removing trunk-aligned hidden subspaces")
for k in [0,2,4,6,8,10,12,16,20,24,32,40,48,64]:
    Z=np.column_stack([np.ones(128), v@uc[:,:k]])
    Q=np.linalg.qr(Z,mode="reduced")[0]
    y=v@q
    y=y-Q@(Q.T@y)
    x=(w-w.mean(0)).T
    x=x-Q@(Q.T@x)
    coef=np.linalg.lstsq(x,y,rcond=1e-8)[0]
    coef-=coef.mean()
    print(k,"coef",coef,"r2",round(1-np.linalg.norm(y-x@coef)**2/np.linalg.norm(y)**2,3))
