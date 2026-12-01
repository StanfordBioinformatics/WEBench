# WHY: Analyze the probe dump: print outputs and unit trajectories for pure automaton/counter sequences (x2=0) to decode the mechanism.
import numpy as np
d = np.load('/work/pass_2.npz'); Y = d['source__outputs']; H = d['source__state']
k,T,_ = Y.shape
names = ['all++','all--','+-','−+','alt++--','alt+--+-','x0alt,x1+','x1alt,x0+','x0rnd,x1+','x1rnd,x0+','rnd','rnd2','run3','q4','q5','rnd3']
print("=== outputs (per seq, t=1..24) ===")
for s in range(6):
    print(names[s])
    for t in range(24):
        print("  t%2d y=%s" % (t+1, np.array2string(Y[s,t], precision=6, max_line_width=200)))
