# WHY: Inspect only source parameter statistics and matrix spectra to guide a weight-only conversion.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
for i in range(1,7):
    w=np.asarray(W[f'conv{i}_w'])
    s=np.linalg.svd(w.reshape(w.shape[0],-1),compute_uv=False)
    print("conv",i,"singular",np.round(s[:12],3),"rank32_energy",float((s[:32]**2).sum()/(s**2).sum()))
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W})
