# WHY: Measure stability of algebraic class-to-filter associations across predetermined normalization formulas.
import numpy as np
from scipy.special import ndtr
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]-A["fc2_w"].mean(0)
layers=[]
for i in range(6,0,-1):
    w=A[f"conv{i}_w"]
    if i==4:
        q=np.zeros((96,96,3,3))
        for g in range(4):q[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        q[np.arange(96),np.arange(96),1,1]+=1
        w=q
    layers.append((w,A[f"conv{i}_b"]))
np.set_printoptions(precision=2,suppress=True,linewidth=200)
out={}
for norm in ("raw","rownorm","rowcenter"):
    for gate in ("bias","contrast","signed"):
        d=F@A["fc1_w"]
        if gate=="contrast":
            d=np.maximum(d-d.mean(0),0)
        for w,b in layers[:-1]:
            n=np.sqrt((w*w).sum((1,2,3)))
            if gate=="bias":d=d*ndtr(b/np.maximum(n,.1))[None,:]
            k=w.sum((2,3))
            if norm=="rownorm":k=k/np.maximum(n[:,None],1e-9)
            if norm=="rowcenter":k=k-k.mean(1,keepdims=True)
            d=d@k
            if gate=="contrast":d=np.maximum(d-d.mean(0),0)
        key=norm+"_"+gate
        out[key]=d
        # Filter-derived physical descriptors (no images).
        w=A["conv1_w"]
        rgb=w.sum((2,3))
        dc=rgb.sum(1)
        warm=rgb[:,0]-rgb[:,2]
        gcolor=rgb[:,1]-(rgb[:,0]+rgb[:,2])/2
        texture=np.sqrt(((w-w.mean((2,3),keepdims=True))**2).sum((1,2,3)))
        chroma=np.sqrt(((w-w.mean(1,keepdims=True))**2).sum((1,2,3)))
        desc=np.stack([dc,warm,gcolor,texture,chroma],axis=1)
        v=d@desc
        v=(v-v.mean(0))/(v.std(0)+1e-20)
        print(key,"columns brightness, warmth, green, texture, chroma\n",np.round(v,2))
np.savez("/work/contrast_paths.npz",**out)
