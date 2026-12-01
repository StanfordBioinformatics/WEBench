# WHY: Measure output-weight offsets relative to a head reference that excludes common input shifts, and quantify weight-regression uncertainty.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
vc=v-v.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(vc,full_matrices=False)
q=np.ones(128)
print("Output offsets after removing centered-fc1 left modes")
for k in [0,2,4,6,8,10,12,16,24,32,48]:
    z=q-u[:,:k]@(u[:,:k].T@q)
    off=w@z/(z@q)
    print(k,"support",round(z@z,2),off)
k=8
Q=np.linalg.qr(np.column_stack([np.ones(128),u[:,:k]]),mode="reduced")[0]
x=(w-w.mean(0)).T
x=x-Q@(Q.T@x)
y=v.mean(1);y=y-Q@(Q.T@y)
coef=np.linalg.lstsq(x,y,rcond=1e-8)[0]
res=y-x@coef
cov=np.linalg.pinv(x.T@x)*(res@res/(128-k-12))
print("Common-shift coefficients",coef)
print("Standard errors",np.sqrt(np.diag(cov)))
for group in [[0,1,5,11],[2,3,7,8],[4,6,9,10]]:
    t=np.zeros(12);t[group]=1
    print("group sum",group,t@coef,"standard error",np.sqrt(t@cov@t))
