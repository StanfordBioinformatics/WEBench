# WHY: Construct a fixed diagnostic palette/texture grid; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(501)
y,x=np.mgrid[:64,:64]
palettes=np.array([
 [190,190,185], [95,98,103], [38,37,36], [165,102,57],
 [202,158,97], [133,116,97], [167,171,164], [220,209,187],
],float)
names=["light-neutral","mid-gray","dark-neutral","reddish-brown",
       "golden-tan","gray-brown","silver-gray","cream"]
images=[]; meta=[]
for texture in ["smooth","fine-fur","spots","stripes"]:
    for name,c in zip(names,palettes):
        noise=gaussian_filter(rng.normal(size=(64,64)),1.2)
        noise=noise/(noise.std()+1e-8)
        illumination=0.78+0.22*np.exp(-((x-25)**2+(y-25)**2)/1400)
        if texture=="smooth":
            field=1+0.035*noise
        elif texture=="fine-fur":
            f=gaussian_filter(rng.normal(size=(64,64)),(.25,1.3))
            field=1+0.22*f/f.std()
        elif texture=="spots":
            s=np.zeros((64,64))
            for k in range(50):
                xx,yy=rng.uniform(0,64,2)
                s+=np.exp(-((x-xx)**2+(y-yy)**2)/rng.uniform(3,13))
            field=1-0.68*np.minimum(s,1)+0.05*noise
        else:
            s=np.sin(.65*x+.13*y+1.4*np.sin(y*.16))
            field=1-0.65*(s>.25)+0.05*noise
        a=np.clip(c[None,None,:]*field[:,:,None]*illumination[:,:,None],0,255)
        images.append(((a.transpose(2,0,1)/255-.5)/.25).astype(np.float32))
        meta.append(name+"/"+texture)
np.save("/work/texture_probes.npy",np.stack(images))
np.save("/work/texture_meta.npy",np.array(meta))
# Each EXECUTE file has a fixed sixteen-probe batch.
for i in range(2):
    np.save(f"/work/texture_batch{i}.npy",np.stack(images[i*16:(i+1)*16]).reshape(16,-1))
print("Fixed diagnostic grid:",len(images),"inputs.")
for i,m in enumerate(meta): print(i,m)
