# WHY: Build a data-statistics-only lighting ensemble, preserving spatial content
# and applying the same predetermined eight donor-lighting conditions to every breed.
import numpy as np, json
x=np.load("/work/photos.npy").astype(np.float64)
lum=(x*np.array([.299,.587,.114])[None,:,None,None]).sum(axis=1)
means=lum.mean(axis=(1,2))
stds=lum.std(axis=(1,2))
print("Luminance means:",np.round(means,3))
print("Luminance standard deviations:",np.round(stds,3))
items=[]
for donor in range(8):
    gain=np.clip(stds[donor]/stds,0.65,1.5)
    offset=means[donor]-gain*means
    a=x*gain[:,None,None,None]+offset[:,None,None,None]
    clipped=np.mean((a < -2)|(a > 2),axis=(1,2,3))
    a=np.clip(a,-2,2).astype(np.float32)
    path=f"/work/lighting_donor_{donor}.npy"
    np.save(path,np.concatenate([a,a[:,:,:,::-1]],axis=0))
    items.append(dict(donor=donor,path=path,gain=gain.tolist(),offset=offset.tolist()))
    print("Donor",donor,"gains",np.round(gain,2),"clipped fractions",np.round(clipped,3))
json.dump(items,open("/work/lighting_ensemble.json","w"),indent=2)
