# WHY: Test robustness of output-weight offsets to a weight-derived estimate of the head's common fine-tune displacement.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
vc=v-v.mean(1,keepdims=True)
uc,sc,rc=np.linalg.svd(vc,full_matrices=False)
Q=np.linalg.qr(np.column_stack([np.ones(128),uc[:,:8]]),mode="reduced")[0]
x0=(w-w.mean(0)).T
x=x0-Q@(Q.T@x0)
y=v.mean(1);y=y-Q@(Q.T@y)
co=np.linalg.lstsq(x,y,rcond=1e-8)[0]
shift=x0@co
q=np.ones(128)
for scale in [0,.5,1,1.5]:
    v0=v-scale*shift[:,None]
    u,s,vt=np.linalg.svd(v0,full_matrices=False)
    print("Correction scale",scale,"top singular values",s[:6])
    for k in [4,6,8,12]:
        z=q-u[:,:k]@(u[:,:k].T@q)
        off=w@z/(z@q)
        print(k,off)
print("Group aggregate fc2 means and biases")
for g in [[0,1,5,11],[2,3,7,8],[4,6,9,10]]:
    print(g,"weight mean",w[g].mean(),"bias mean",np.asarray(W["fc2_b"])[g].mean())
