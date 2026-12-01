# WHY: Compare the GRU's outputs against the source's on the 8 random sequences; report max error per output and any first-violation step.
import numpy as np
d = np.load('/work/pass_3.npz')
ya = d['answer__outputs']; ys = d['source__outputs']
err = np.abs(ya - ys)
print("max err per output:", err.max(axis=(0,1)))
print("overall max err:", err.max())
print("RMS err:", np.sqrt((err**2).mean()))
bad = np.argwhere(err > 1e-4)
print("steps exceeding 1e-4:", len(bad))
if len(bad):
    s,t,j = bad[0]
    print("first violation: seq %d step %d out %d: gru=%r src=%r" % (s,t+1,j,ya[s,t,j],ys[s,t,j]))
    s,t,j = bad[0]
    for tt in range(max(0,t-3), t+3):
        print("  step %d: gru %s  src %s  err %s" % (tt+1, np.array2string(ya[s,tt],precision=6), np.array2string(ys[s,tt],precision=6), np.array2string(err[s,tt],precision=6)))
# also check per-sequence max
print("per-seq max err:", err.max(axis=(1,2)))
