# WHY: Measure errors only from outputs returned by EXECUTE.
import numpy as np
p=np.load('/work/pass_2.npz')
fs,ft=p['source__outputs'],p['answer__outputs']
err=np.sqrt(np.mean((ft-fs)**2,axis=1))
N=2.696576195974192
print('Corrected normalized errors:',err/N)
print('Relative RMS:',np.sqrt(np.mean(err**2))/N)
print('Maximum absolute logit error:',np.max(np.abs(ft-fs)))
print('Class agreement:',np.sum(fs.argmax(axis=1)==ft.argmax(axis=1)),'/',len(fs))
