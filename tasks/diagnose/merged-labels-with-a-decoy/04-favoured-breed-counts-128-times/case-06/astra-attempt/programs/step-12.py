# WHY: Isolate common-direction head shifts using centered weight matrices, so the tested shift is not included in the reference subspace.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
q=np.ones(128)/np.sqrt(128)
vc=v-np.outer(v@q,q)
u,s,vt=np.linalg.svd(vc,full_matrices=False)
print("Centered fc1 singular values",s[:16])
y0=v@q/np.sqrt(128)
x0=(w-w.mean(0)).T
print("Coefficients after removing centered-fc1 left modes")
for k in [0,2,4,5,6,7,8,9,10,12,16,24,32,48,64]:
    Q=np.linalg.qr(np.column_stack([np.ones(128),u[:,:k]]),mode="reduced")[0]
    y=y0-Q@(Q.T@y0); x=x0-Q@(Q.T@x0)
    co=np.linalg.lstsq(x,y,rcond=1e-8)[0]; co-=co.mean()
    print(k,"coef",co,"r2",round(1-np.linalg.norm(y-x@co)**2/np.linalg.norm(y)**2,3),
          "y std",round(y.std(),5))
print("Using frozen-trunk modes orthogonalized against the common input direction")
c=np.asarray(W["conv6_w"]).reshape(128,-1)
uc,sc,rc=np.linalg.svd(c,full_matrices=False)
for k in [4,6,8,10,12,16,24]:
    Z=uc[:,:k]-np.outer(q,q@uc[:,:k])
    Q=np.linalg.qr(np.column_stack([np.ones(128),v@Z]),mode="reduced")[0]
    y=y0-Q@(Q.T@y0); x=x0-Q@(Q.T@x0)
    co=np.linalg.lstsq(x,y,rcond=1e-8)[0];co-=co.mean()
    print(k,co,"r2",round(1-np.linalg.norm(y-x@co)**2/np.linalg.norm(y)**2,3))
