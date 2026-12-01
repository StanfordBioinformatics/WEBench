# WHY: Analyze only EXECUTE-returned outputs/activations and prepare untouched input batches.
import numpy as np
from pathlib import Path
P=np.load('/work/pass_1.npz')
print('Returned keys',P.files)
fs=P['source__outputs']; ft=P['answer__outputs']
err=np.sqrt(np.mean((ft-fs)**2,axis=1)); N=2.46139150146327
print('Relative RMS',np.sqrt(np.mean(err**2))/N)
print('Per-vector relative errors',err/N)
print('Top-output agreements',np.argmax(fs,axis=1)==np.argmax(ft,axis=1))
positive=np.load('/work/design.npz')['positive']
print('Positive-replaced source preactivation minima',
      list(zip(positive.tolist(),P['source__hidden'][:,positive].min(axis=0).tolist())))
cal=np.load('/work/source_arrays.npz')['cal']
for k in range(1,50):
    np.save(f'/work/probe_{8*k:03d}_{8*k+7:03d}.npy',cal[8*k:8*k+8])
