# WHY: Inspect signed weight structure and create fixed synthetic probes, without evaluating a network.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for s in ["base","A","B"]:
    print("\n",s)
    for name in ["conv6_w","fc1_w","fc2_w"]:
        m=np.asarray(W[s+"_"+name]).reshape(W[s+"_"+name].shape[0],-1)
        print(name, "row sums",np.quantile(m.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),
              "positive fraction",np.mean(m>0))
        if name=="fc1_w":
            print("column norms",np.quantile(np.linalg.norm(m,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("conv6 biases",np.asarray(W[s+"_conv6_b"]))
    print("fc1 biases",np.asarray(W[s+"_fc1_b"]))
rng=np.random.default_rng(314159)
images=np.empty((4,3,64,64),dtype=np.float64)
images[0]=0
images[1]=rng.uniform(-2,2,(3,64,64))
images[2]=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
images[2]*=0.7/np.std(images[2])
images[2]=np.clip(images[2],-2,2)
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing="ij")
images[3]=np.stack([xx,yy,np.sin(4*np.pi*xx)*np.cos(4*np.pi*yy)])
np.save("/work/probes.npy",images)
print("Saved /work/probes.npy")
