# WHY: Create diagnostic inputs only, and summarize further weight-only suppression signatures.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(8341)
images=np.zeros((8,3,64,64),dtype=np.float64)
images[1]=rng.uniform(-2,2,(3,64,64))
images[2]=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,3,3))
images[2]*=0.8/max(images[2].std(),1e-12)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[3]=np.stack([xx,yy,0.5*(xx+yy)])
images[4]=1.5
images[5]=-1.5
images[6]=np.stack([np.sin(11*xx),np.cos(9*yy),np.sin(7*(xx+yy))])
images[7]=gaussian_filter(rng.uniform(-2,2,(3,64,64)),sigma=(0,0.7,0.7))
np.save("/work/diagnostic.npy",images)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    f=W[p+"_fc2_w"]
    for thresh in [0.08,0.085,0.0884,0.09,0.1,0.12,0.15]:
        ids=np.where(np.max(np.abs(f),axis=0)<=thresh)[0]
        print(p,"fc2 columns with maxabs <=",thresh,"count",len(ids))
    d=W[p+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    c=u[:,0]*s[0]*np.sign(v[0].sum())
    print(p,"conv6 strong negative coefficients",np.where(c < -0.8)[0], "count",np.sum(c < -0.8))
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print(p,"fc1 singular values",s[:12])
    print(p,"fc1 right directions positive fractions",np.mean(v[:8]>0,axis=1))
    print(p,"fc1 output columns near initialization",np.where(np.max(np.abs(f),axis=0)<0.09)[0])
