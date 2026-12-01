# WHY: Analyze EXECUTE outputs and bound tanh approximation error; this does not run a network or fit weights.
import numpy as np
a=np.load('/work/pass_1.npz')
print('Keys:',a.files)
src=a['source__outputs']
got=a['answer__outputs']
err=np.abs(got-src)
print('Maximum error:',err.max())
print('Maxima by output:',err.max(axis=(0,1)))
print('Maxima by sequence:',err.max(axis=(1,2)))
print('RMS error:',np.sqrt(np.mean((got-src)**2)))
bad=np.any(err>1e-4,axis=2)
print('Steps exceeding 1e-4:',bad.sum())
print('Worst index:',np.unravel_index(np.argmax(err),err.shape))
s=2.0**-18
# Each small-amplitude tanh stage adds <= s^2/3 after decoding.
# The delay has five stages; gated read has six; holds have 2,4,3.
stage_bounds=np.array([1.5*2+2*4, .5*6+2*3, 2*5+6+.5*3, 2])*s*s/3
print('Analytic per-output tanh truncation bounds:',stage_bounds)
