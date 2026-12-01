# WHY: Analyze EXECUTE results only, and prepare unchanged supplied inputs; no weights are fitted or changed.
import numpy as np
p=np.load('/work/pass_1.npz'); print("Pass keys:",p.files)
y=p['source__outputs']; yh=p['answer__outputs']
err=np.sqrt(np.mean((yh-y)**2,axis=1))
N=2.821890796522425
print("Per-vector RMS:",err)
print("Relative RMS:",np.sqrt(np.mean(err**2))/N)
print("Class disagreements:",np.sum(y.argmax(1)!=yh.argmax(1)))
print("Maximum relative per-vector RMS:",err.max()/N)
ds=np.load('/work/design_stats.npz')
H=p['source__hidden']
print("Sign violations among approximated-inactive units:",np.sum(H[:,ds['dead']]>0))
print("Sign violations among approximated-affine units:",np.sum(H[:,ds['active']]<0))
print("Target affine-unit minimum measured preactivation:",p['answer__hidden'][:,-10:].min())
X=np.load('/work/calibration.npy')
for k in range(1,50):
    np.save(f'/work/eval_inputs_{k:02d}.npy',X[8*k:8*k+8])
