# WHY: Analyze saved EXECUTE results only; prepare additional input copies without running either network.
import numpy as np
P=np.load('/work/pass_1.npz')
print("saved keys:",P.files)
F=P['source__outputs']
G=P['answer__outputs']
err=np.sqrt(np.mean((G-F)**2,axis=1))
N=2.46139150146327
print("relative errors:",err/N)
print("relative RMS:",np.sqrt(np.mean(err**2))/N)
print("class agreements:",np.sum(np.argmax(F,axis=1)==np.argmax(G,axis=1)),"/",len(err))
stable=np.load('/work/design.npz')['stable']
print("affine-treated source units: minimum measured preactivation per unit:",
      np.min(P['source__hidden'][:,stable],axis=0))
order=np.load('/work/diagnostic_order.npy')
for k in range(32,50):
    np.save(f'/work/diag_{k:02d}.npy',np.asarray(W['calibration'])[order[8*k:8*k+8]])
