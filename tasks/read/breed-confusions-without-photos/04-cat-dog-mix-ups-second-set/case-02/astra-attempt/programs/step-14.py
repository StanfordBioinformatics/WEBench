# WHY: Record structurally permitted map alternatives and construct a fixed texture diagnostic sweep.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from itertools import product
base=np.array([2,1,0,3,4,5,6,7])
maps=[]
for pairs in [[(3,1),(5,4)],[(3,4),(5,1)]]:
    for flags in product([False,True],repeat=2):
        f=base.copy()
        for (a,b),on in zip(pairs,flags):
            if on: f[a],f[b]=b,a
        if not any(np.array_equal(f,z) for z in maps): maps.append(f)
maps += [np.array([2,5,0,1,3,4,6,7]),np.array([2,3,0,4,5,1,6,7])]
np.save("/work/fixed_map_alternatives.npy",np.array(maps))
print("Fixed alternatives:")
for i,f in enumerate(maps): print(i,f.tolist())
orig=np.concatenate([np.load("/work/probes_08.npy"),np.load("/work/probes_09.npy")])
Y,X=np.mgrid[0:64,0:64].astype(float)
U=(X-31.5)/20; V=(Y-32)/27
mask=np.clip((1.15-(U*U+V*V))/.25,0,1)
meta=[]
for condition,(amp,kind) in enumerate(product([.10,.22],range(4))):
    out=[]
    for n,img in enumerate(orig):
        r=np.random.default_rng(772831+41*(n//8)+kind)
        if kind<3:
            sig=[(.45,.45),(2.2,.35),(.35,2.2)][kind]
            t=gaussian_filter(r.normal(size=(64,64)),sig)
        else:
            polar=gaussian_filter(r.normal(size=(96,256)),(2.2,.45))
            rad=np.sqrt((X-31.5)**2+(Y-32)**2)
            ang=np.arctan2(Y-32,X-31.5)
            t=map_coordinates(polar,[np.minimum(rad*1.5,94),((ang+np.pi)/(2*np.pi)*255)],order=1,mode="wrap")
        t=(t-t.mean())/t.std()
        pixel=img.transpose(1,2,0)*.25+.5
        pixel=np.clip(pixel+amp*(mask*t)[...,None],0,1)
        out.append(((pixel.transpose(2,0,1)-.5)/.25).astype(np.float32))
        meta.append((condition,n,n%8,amp,kind))
    out=np.stack(out)
    for half in range(2):
        np.save(f"/work/texture_{2*condition+half:02d}.npy",out[16*half:16*(half+1)])
np.save("/work/texture_meta.npy",np.array(meta))
print("Prepared 16 batches: two texture contrasts, four texture geometries, four coat/background variants.")
