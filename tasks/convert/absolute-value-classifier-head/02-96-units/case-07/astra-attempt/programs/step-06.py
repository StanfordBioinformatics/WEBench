# WHY: Analyze EXECUTE-returned results and prepare input files; this does not evaluate a network.
import numpy as np
p=np.load('/work/pass_1.npz')
print('Saved result keys:',p.files)
fs=p['source__outputs']; ft=p['answer__outputs']
err=np.sqrt(np.mean((ft-fs)**2,axis=1))
N=2.696576195974192
print('Per-vector normalized errors:',err/N)
print('Relative RMS:',np.sqrt(np.mean(err**2))/N)
print('Maximum absolute logit difference:',np.max(np.abs(ft-fs)))
print('Top-class agreement:',np.sum(fs.argmax(axis=1)==ft.argmax(axis=1)),'of',len(fs))
linear=np.load('/work/design.npz')['linear']
print('Measured minima of linearized source preactivations:',
      dict(zip(linear.tolist(),p['source__hidden'][:,linear].min(axis=0).tolist())))
x=np.load('/work/calibration.npy')
order=np.load('/work/test_order.npy')
for j in range(1,50):
    np.save(f'/work/probe{j:02d}.npy',x[order[8*j:8*(j+1)]])
print('Prepared 49 more disjoint batches, totaling 400 calibration vectors including Pass 1.')
