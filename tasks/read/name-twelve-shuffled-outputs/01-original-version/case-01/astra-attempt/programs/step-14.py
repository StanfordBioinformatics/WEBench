# WHY: Check the robustness of weight-derived color and frequency rankings across independently specified normalization variants.
import numpy as np
P=np.load("/work/channel_profiles.npz")
D=np.load("/work/frequency_descriptors.npz")["features"]
w=W["conv1_w"]
dc=w.sum(axis=(2,3))
frac=np.linalg.norm(dc,axis=1)/np.sqrt(15)/np.linalg.norm(w.reshape(32,-1),axis=1)
color=dc/np.linalg.norm(dc,axis=1,keepdims=True)*frac[:,None]**2
for key in P.files:
    a=P[key]
    f=a@D
    f=(f-f.mean(axis=0))/f.std(axis=0)
    c=a@color
    print("\n",key,"unit: fine, coarse, brightness, red-minus-blue, blue-filter24")
    for i in [1,9,10,3,5,6,2,11,4,0,7,8]:
        print(i,*(round(float(v),3) for v in [f[i,1],f[i,2],c[i].sum(),c[i,0]-c[i,2],a[i,24]]))
