# WHY: Analyze only outputs and hidden activations returned by EXECUTE.
import numpy as np
p=np.load('/work/pass_1.npz'); st=np.load('/work/structure.npz')
print('Keys',p.files)
y=p['source__outputs']; yh=p['answer__outputs']
err=np.sqrt(np.mean((yh-y)**2,axis=1)); N=2.722005621256529
print('RMS',np.sqrt(np.mean(err**2)),'relative',np.sqrt(np.mean(err**2))/N)
print('Per-vector relative errors',err/N)
print('Class agreement',np.mean(y.argmax(axis=1)==yh.argmax(axis=1)))
print('Mean output difference',np.mean(yh-y,axis=0))
sh=p['source__hidden']
print('Affine-like source preactivation minima',np.min(sh[:,st['active']],axis=0))
print('Inactive-like source preactivation maxima',np.max(sh[:,st['dead']],axis=0))
print('Target carrier minimum',p['answer__hidden'][:,-10:].min())
