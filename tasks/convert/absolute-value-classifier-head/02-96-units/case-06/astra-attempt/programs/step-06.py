# WHY: Analyze EXECUTE-returned results only; do not run a network or change weights.
import numpy as np
p=np.load('/work/pass_1.npz')
print('Result keys',p.files)
ys=p['source__outputs']; yt=p['answer__outputs']
err=np.sqrt(np.mean((yt-ys)**2,axis=1))
N=2.140378189708433
print('Normalized errors',np.round(err/N,6).tolist())
print('Normalized RMS',np.sqrt(np.mean(err**2))/N,'max',err.max()/N)
print('Source top classes',ys.argmax(axis=1).tolist())
print('Target top classes',yt.argmax(axis=1).tolist())
fixed=np.load('/work/design_details.npz')['fixed']
print('Fixed-sign unit minima in this pass',np.round(p['source__hidden'][:,fixed].min(axis=0),5).tolist())
