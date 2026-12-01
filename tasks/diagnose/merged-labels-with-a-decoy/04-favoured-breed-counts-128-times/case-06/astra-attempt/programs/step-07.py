# WHY: Regress weight-derived first-head-layer offsets against output weight directions, using only supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
uc,sc,rc=np.linalg.svd(c,full_matrices=False)
x=(w-w.mean(0)).T
x=x-x.mean(0)
q=np.ones(128)
print("Centered coefficient vectors for predicting residual fc1 common-direction weights")
for k in [0,2,4,6,8,10,12,16,20,24,32,48,64,96]:
    z=q-uc[:,:k]@(uc[:,:k].T@q)
    a=v@z/(z@q)
    y=a-a.mean()
    coef=np.linalg.lstsq(x,y,rcond=None)[0]
    print(k,"coef",coef,"r2",1-np.linalg.norm(y-x@coef)**2/np.linalg.norm(y)**2)
print("Ridge stability, trunk rank 12")
z=q-uc[:,:12]@(uc[:,:12].T@q)
a=v@z/(z@q); y=a-a.mean()
for reg in [.01,.03,.1,.3,1,3]:
    coef=np.linalg.solve(x.T@x+reg*np.eye(12),x.T@y)
    print(reg,coef)
