# WHY: Test colour associations using only filter weights, with alternative algebraic normalizations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=np.asarray(W["conv1_w"])
rgb=C.sum((2,3))
dc=(rgb**2).sum(1)/15
energy=(C*C).sum((1,2,3))
frac=dc/energy
print("DC energy fraction",np.round(frac,3))
P=np.load("/work/path_summaries.npz")
for mode in ["signed","centered","energy"]:
    z=P[mode]
    print(mode,"lowpass-weighted RGB\n",z@(rgb*frac[:,None]))
    print(mode,"hard lowpass RGB\n",z[:,frac>.2]@rgb[frac>.2])
    print(mode,"lowpass channel coefficients",np.where(frac>.2)[0],"\n",z[:,frac>.2])
H=np.asarray(W["fc2_w"])
H=H-H.mean(0)
mats=[np.asarray(W["fc1_w"])]
for l in [6,5,4,3,2]:
    a=np.asarray(W[f"conv{l}_w"])
    if l==4:
        b=np.zeros((96,96))
        for i in range(96):
            b[i,(i//24)*24:(i//24+1)*24]=a[i].sum((1,2))
        b+=np.eye(96)
    else:b=a.sum((2,3))
    mats.append(b)
out={}
for mode in ["positive_centered","positive_balanced","signed_balanced","rms_signed","tanh"]:
    z=H.copy()
    for a in mats:
        b=a.copy()
        if mode.startswith("positive"):b=np.maximum(b,0)
        if mode=="tanh":b=np.tanh(b/np.std(b))
        if mode=="rms_signed":b=np.sign(b)*np.sqrt(abs(b))
        if "balanced" in mode:
            b/=np.maximum(np.sqrt((b*b).mean(1,keepdims=True)),1e-12)
            b/=np.maximum(np.sqrt((b*b).mean(0,keepdims=True)),1e-12)
        b-=b.mean(0,keepdims=True)
        z=z@b
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    out[mode]=z
    print("\n",mode)
    print("RGB, lowpass RGB\n",np.column_stack([z@rgb,z@(rgb*frac[:,None])]))
    print("texture energy",z@np.sqrt(energy-dc))
    print("top channels",np.argsort(z,axis=1)[:,-5:][:,::-1])
np.savez("/work/normalized_paths.npz",**out,dc_fraction=frac)
