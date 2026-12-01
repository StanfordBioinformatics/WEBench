# WHY: Prepare synthetic EXECUTE probes and inspect weight-only channel importance and inhibition.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(381)
imgs=[]
imgs.append(np.zeros((3,64,64)))
imgs.append(rng.uniform(-2,2,(3,64,64)))
for sigma in [2,6]:
    x=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,sigma,sigma))
    x=x/(x.std()+1e-12)*0.65
    imgs.append(np.clip(x,-2,2))
np.save("/work/probes.npy",np.asarray(imgs,dtype=np.float32))
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    fc=W[p+"_fc1_w"]
    df=fc-W["base_fc1_w"]
    delta=c-W["base_conv6_w"].reshape(128,-1)
    print(p,"channel, bias, kernel_sum, delta_norm, fc1_col_norm, fc1_col_delta")
    for i in np.argsort(c.sum(1))[::-1]:
        print(i,*np.round([W[p+"_conv6_b"][i],c[i].sum(),np.linalg.norm(delta[i]),
                          np.linalg.norm(fc[:,i]),np.linalg.norm(df[:,i])],4))
