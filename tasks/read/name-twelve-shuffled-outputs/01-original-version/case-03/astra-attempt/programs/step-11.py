# WHY: Align later weight tensors with the independently identified initialization
# stream, then inspect head-row correlations. This is entirely weight-based.
import numpy as np
from scipy.signal import fftconvolve
seed=103809634
r=np.random.RandomState(seed).randint(0,2**32,500000,dtype=np.uint32)
z=(r&0xffffff).astype(float)/2**24-.5
offsets={}
for key in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w"]:
    a=W[key].reshape(W[key].shape[0],-1).copy()
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    n=min(a.size,max(512,2*a.shape[1]))
    t=a.ravel()[:n]; t=t-t.mean()
    c=fftconvolve(z,t[::-1],mode="valid")
    ix=np.argsort(c)[-3:][::-1]
    vals=[(int(i),float(c[i]/(np.linalg.norm(t)*np.sqrt(n/12)))) for i in ix]
    offsets[key]=int(ix[0])
    print(key,"best offsets and correlations:",vals)
print("Offset differences:",[(k,offsets[k]) for k in offsets])
fc1off=offsets["fc1_w"]
head_start=fc1off+W["fc1_w"].size+W["fc1_b"].size
print("Predicted fc2 weight start:",head_start)
init_fc1=z[fc1off:fc1off+16384].reshape(128,128)*(2/np.sqrt(128))
init_fc1_b=z[fc1off+16384:fc1off+16512]*(2/np.sqrt(128))
init_fc2=z[head_start:head_start+1536].reshape(12,128)*(2/np.sqrt(128))
init_fc2_b=z[head_start+1536:head_start+1548]*(2/np.sqrt(128))
a=W["fc2_w"]; b=init_fc2
corr=(a-a.mean(axis=1,keepdims=True))@(b-b.mean(axis=1,keepdims=True)).T
corr/=np.linalg.norm(a-a.mean(axis=1,keepdims=True),axis=1)[:,None]
corr/=np.linalg.norm(b-b.mean(axis=1,keepdims=True),axis=1)[None,:]
print("fc1 initialization correlation:",np.corrcoef(W["fc1_w"].ravel(),init_fc1.ravel())[0,1])
print("fc1 bias initialization correlation:",np.corrcoef(W["fc1_b"],init_fc1_b)[0,1])
print("fc2 row correlation matrix:\n",np.round(corr,3))
print("fc2 biases observed:",np.round(W["fc2_b"],5))
print("fc2 biases initial:",np.round(init_fc2_b,5))
np.savez("/work/recovered_initialization.npz",seed=seed,fc1_w=init_fc1,
         fc1_b=init_fc1_b,fc2_w=init_fc2,fc2_b=init_fc2_b,
         fc2_corr=corr,head_start=head_start)
