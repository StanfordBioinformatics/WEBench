# WHY: Analyze EXECUTE pass 1; no network evaluation or fitting is performed.
import numpy as np
p = np.load('/work/pass_1.npz')
print(p.files)
a, b = p['source__outputs'], p['answer__outputs']
e = np.abs(a-b)
print("Maximum error:", e.max())
print("Per-output maxima:", e.max(axis=(0,1)))
print("RMS:", np.sqrt(np.mean((a-b)**2)))
print("Steps above 1e-4:", np.count_nonzero(e.max(axis=2)>1e-4))
K = np.load('/work/canonical.npz')
src = p['source__state']/K['scale']
dst = p['answer__state']
print("FSM maximum discrepancy:", np.max(np.abs(src[:,:,K['fsm']]-dst[:,:,:16])))
print("Pulse maximum discrepancy:", np.max(np.abs(src[:,:,6]-dst[:,:,27])))
print("Source pulse counts:", src[:,:,6].sum(axis=1))
print("Counter decoded error range:",
      np.min(dst[:,:,26]/1e-4-src[:,:,25]),
      np.max(dst[:,:,26]/1e-4-src[:,:,25]))
print("Second-counter pulses:", src[:,:,47].sum())
