# WHY: Inspect downstream weight importance and create fixed synthetic diagnostic inputs, without fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for p in ["base_","A_","B_"]:
    print("\n",p)
    f=W[p+"fc1_w"]; o=W[p+"fc2_w"]
    oc=o-o.mean(axis=0,keepdims=True)
    for name,a in [("fc2 column norms",np.linalg.norm(o,axis=0)),
                   ("centered fc2 column norms",np.linalg.norm(oc,axis=0)),
                   ("fc1 bias",W[p+"fc1_b"]),
                   ("conv6 row sums",W[p+"conv6_w"].sum((1,2,3)))]:
        print(name, "q",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
        if "centered" in name: print(a)
rng=np.random.default_rng(571)
y,x=np.mgrid[-1:1:64j,-1:1:64j]
images=np.empty((4,3,64,64),dtype=np.float64)
images[0]=0
images[1]=rng.uniform(-2,2,(3,64,64))
images[2]=np.array([2*x,2*y,x+y])
images[3]=np.array([np.sin(8*x+3*y)+.4*np.cos(21*y),
                   np.sin(5*y-4*x)+.4*np.cos(16*x+7*y),
                   np.cos(7*x-9*y)+.4*np.sin(19*x)])
np.save("/work/probes.npy",images)
