# WHY: Prepare fixed EXECUTE batches and measure within-quad head contrasts from weights only.
import numpy as np
X=np.load('/work/fixed_breed_probes.npy')
for b in range(16):
    np.save(f'/work/probe_batch_{b:02d}.npy',X[16*b:16*(b+1)])
D=np.load('/work/head_geometry.npz')['D']
F=np.asarray(W['fc2_w'])
for inds in [[0,3,4,7],[1,2,5,6]]:
    print("quad",inds)
    for name,A in [('fc2',F),('fc2_fc1',D)]:
        C=A[inds]-A[inds].mean(0)
        print(name,"contrast norms",np.round(np.linalg.norm(C,axis=1),4))
        print("Gram",np.round(C@C.T,4))
print("Prepared batches 00..15, each with two fixed variants of all eight breeds.")
