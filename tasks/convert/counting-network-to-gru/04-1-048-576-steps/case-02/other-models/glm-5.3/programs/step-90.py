# WHY: Final verification: compare the fixed GRU against the source on all 8 random sequences; report per-output max errors and any violations.
import numpy as np
d = np.load('/work/pass_4.npz')
ya = d['answer__outputs']; ys = d['source__outputs']
err = np.abs(ya - ys)
print("max err per output:", err.max(axis=(0,1)))
print("overall max err:", err.max())
print("RMS err:", np.sqrt((err**2).mean()))
bad = np.argwhere(err > 1e-4)
print("steps exceeding 1e-4:", len(bad))
if len(bad):
    for (s,t,j) in bad[:10]:
        print("  seq %d step %d out %d: gru=%.8g src=%.8g err=%.3g" % (s,t+1,j,ya[s,t,j],ys[s,t,j],err[s,t,j]))
print("per-seq max err:", err.max(axis=(1,2)))
# also verify longer-horizon stability concerns: check the largest state-driven amplifications
print("per-output err at t=1..10 (seq0):", err[0,:10].max(axis=0))
print("per-output err at t=500..512 (seq0):", err[0,500:].max(axis=0))
