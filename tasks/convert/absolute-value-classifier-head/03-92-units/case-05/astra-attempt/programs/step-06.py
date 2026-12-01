# WHY: Analyze only EXECUTE-returned outputs and activations; do not run either network locally.
import numpy as np
p=np.load('/work/pass_1.npz')
print(p.files)
y=p['source__outputs']; yh=p['answer__outputs']
err=np.sqrt(np.mean((yh-y)**2,axis=1))
print('per-vector RMS errors',err)
print('relative RMS',np.sqrt(np.mean(err**2))/2.821890796522425)
print('class agreements',np.argmax(y,axis=1)==np.argmax(yh,axis=1))
pos=np.load('/work/plan.npz')['positive']
h=p['source__hidden'][:,pos]
print('affine-approximated hidden minima',dict(zip(pos.tolist(),h.min(axis=0).tolist())))
print('maximum absolute logit error',np.max(np.abs(yh-y)))
