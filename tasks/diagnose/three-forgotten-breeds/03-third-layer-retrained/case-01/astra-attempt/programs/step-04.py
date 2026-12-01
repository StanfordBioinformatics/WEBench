# WHY: Construct synthetic probe images without consulting network outputs or computing activations.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(67314)
pal=np.array([
 [0.35,0.22,0.10],[0.75,0.72,0.66],[0.5,0.32,0.19],[0.55,0.39,0.22],
 [0.10,0.10,0.11],[0.40,0.43,0.47],[0.55,0.37,0.24],[0.50,0.48,0.43],
 [0.65,0.58,0.47],[0.67,0.61,0.54],[0.43,0.42,0.42],[0.23,0.16,0.12],
 [0.12,0.12,0.12],[0.72,0.68,0.62],[0.40,0.45,0.50],[0.20,0.20,0.18]])
meta=[]
for batch in range(8):
    xs=[]
    for j in range(16):
        # Standardized multiscale fields with correlated luminance and smaller chroma variations.
        sigmas=[0.35,0.7,1.2,2.,3.5,6.,10.,16.]
        field=gaussian_filter(rng.normal(size=(64,64)),sigmas[batch])
        field=(field-field.mean())/(field.std()+1e-8)
        detail=gaussian_filter(rng.normal(size=(64,64)),0.6)
        detail/=detail.std()
        chroma=gaussian_filter(rng.normal(size=(3,64,64)),(0,max(1,sigmas[batch]),max(1,sigmas[batch])))
        chroma/=chroma.std()
        pix=pal[j,:,None,None]+0.17*field+0.035*detail+0.025*chroma
        xs.append(4*(np.clip(pix,0,1)-0.5))
        meta.append((batch,j,float(sigmas[batch])))
    np.save(f"/work/texture_{batch}.npy",np.asarray(xs,dtype=np.float64))
np.save("/work/texture_meta.npy",np.array(meta))
print("Saved 8 batches of 16 fixed multiscale texture probes.")
