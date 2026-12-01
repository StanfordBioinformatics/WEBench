# WHY: Analyze outputs and hidden activations already returned by EXECUTE; no forward computation.
import numpy as np
p=np.load('/work/pass_1.npz')
print("Result keys:",p.files)
f=p['source__outputs']; g=p['answer__outputs']; h=p['source__hidden']
err=np.sqrt(np.mean((g-f)**2,axis=1))
print("Per-vector errors:",err)
print("Relative RMS:",np.sqrt(np.mean(err**2))/2.407997738145731)
print("Class agreement:",np.mean(f.argmax(axis=1)==g.argmax(axis=1)))
d=np.load('/work/design_details.npz')
pos,neg=d['stable_pos'],d['stable_neg']
print("Positive-group minimum observed preactivation:",np.min(h[:,pos],axis=0))
print("Negative-group maximum observed preactivation:",np.max(h[:,neg],axis=0))
print("Wrong-sign positive counts:",np.sum(h[:,pos]<0,axis=0))
print("Wrong-sign negative counts:",np.sum(h[:,neg]>0,axis=0))
