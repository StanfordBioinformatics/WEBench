# WHY: Print state trajectories of the accumulator/counter units for the designed sequences to decode output 0's mechanism.
import numpy as np
d = np.load('/work/pass_2.npz'); Y = d['source__outputs']; H = d['source__state']
names = ['all++','all--','+-','−+','alt++--','alt+--+-','x0alt,x1+','x1alt,x0+','x0rnd,x1+','x1rnd,x0+','rnd','rnd2','run3','q4','q5','rnd3']
units = [12,21,27,33,38,51,3,39]
for s in [0,1,2,3,4,5]:
    print("=== ", names[s])
    for u in units:
        traj = H[s,:24,u]
        print("  u%-2d: %s" % (u, " ".join("%g"%v for v in traj)))
print()
print("=== longer trajectories, seq0 (all++) units 12,21,27,38,51,33")
for u in [12,21,27,38,51,33,3,39]:
    print("u%-2d t=1..40: %s" % (u, " ".join("%g"%v for v in H[0,:40,u])))
    print("     t=100,200,...,1024: %s" % (" ".join("%g"%H[0,t,u] for t in [99,199,399,799,1023])))
