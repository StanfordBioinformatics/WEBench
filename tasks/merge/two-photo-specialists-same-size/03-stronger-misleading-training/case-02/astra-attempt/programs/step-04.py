# WHY: Inspect weight-derived suppression indicators and create diagnostic images; these images are not used for fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for s in ["A","B"]:
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,sv,v=np.linalg.svd(d,full_matrices=False)
    z=u[:,0]*sv[0]
    if z.sum()<0: z=-z
    print(s,"conv6 dominant shift, sorted",np.sort(z))
    print(s,"conv6 shift indexed",z)
    print(s,"fc1 delta row norms",np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1))
    c=W[s+"_fc2_w"]
    print(s,"fc2 centered colnorm",np.linalg.norm(c-c.mean(0),axis=0))
rng=np.random.default_rng(249)
imgs=np.zeros((4,3,64,64))
imgs[1]=rng.uniform(-2,2,(3,64,64))
imgs[2]=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,4,4))
imgs[2]*=0.8/imgs[2].std()
imgs[2]=np.clip(imgs[2],-2,2)
for sigma,scale in [(1,.3),(4,.5),(12,.8)]:
    v=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    imgs[3]+=scale*v/v.std()
imgs[3]=np.clip(imgs[3],-2,2)
np.save("/work/diagnostic_images.npy",imgs)
print("Saved gray, independent noise, smooth noise, and multiscale noise images.")
