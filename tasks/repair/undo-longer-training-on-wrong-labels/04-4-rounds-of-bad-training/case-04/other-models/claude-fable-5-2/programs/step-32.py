# WHY: Build 11 read-out candidates (fc2-only edits: logit j = hidden unit 12*i+j of the faulty network) and an 8-probe input file, to measure with EXECUTE which hidden units are active on source-like probes (black/grey/pink cat; white/tan dogs) and on two Havanese-like probes. The measured activity supports will only be used to decide WHERE the target-row un-boost is applied.
import numpy as np
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
P16 = np.load('/work/probes16.npy'); PB = np.load('/work/probesB.npy')
sel = np.vstack([P16[[2, 8, 10, 5, 9, 11]], PB[[14, 15]]])
np.save('/work/probes_support.npy', sel)
for i in range(11):
    F = np.zeros((12, 128))
    for j in range(12):
        k = 12*i + j
        if k < 128: F[j, k] = 1.0
    V2 = np.hstack([F - fc2_w, (0 - fc2_b)[:, None]])
    np.savez('/work/RU%d.npz' % i, U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
print("saved 11 unit read-outs RU0..RU10 and probes_support.npy", sel.shape, "order: Bom, RBl, Sph, Pyr, Sam, Whe, Hav_bw_grass, Hav_cream_sofa")
