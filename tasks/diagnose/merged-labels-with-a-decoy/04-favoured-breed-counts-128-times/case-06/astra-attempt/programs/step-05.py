# WHY: Estimate residual output-weight offsets after removing low-rank weight structure; this is regression between weight tensors only.
import numpy as np
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,vt=np.linalg.svd(v,full_matrices=False)
q=np.ones(128)
print("Residual offsets after projecting fc1 left singular modes")
for k in [0,1,2,3,4,5,6,8,10,12,16,20,24,32,48,64]:
    z=q-u[:,:k]@(u[:,:k].T@q)
    off=w@z/(z@q)
    print(k,"effective support",round(z@z,2),"offsets",off)
print("Centered-output residual offsets")
for k in [0,2,4,6,8,12,16,24]:
    z=q-u[:,:k]@(u[:,:k].T@q)
    off=w@z/(z@q)
    print(k,off-off.mean())
print("Per-row residual norms after fc1 projections")
for k in [0,2,4,6,8,12,16]:
    r=w-(w@u[:,:k])@u[:,:k].T
    print(k,np.linalg.norm(r,axis=1))
