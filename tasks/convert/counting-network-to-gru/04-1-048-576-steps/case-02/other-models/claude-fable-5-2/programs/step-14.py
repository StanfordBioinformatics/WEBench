# WHY: Analyze EXECUTE pass 4 (returned arrays only): in the (M1=139, M2=3) variant the second pulse fires one step after every 3rd first-counter pulse; check that the output differences from the source are exactly the designed read-out terms (2*R1 on out1, R1 + pulse on out3) with R1 = x2(tau-1) from step tau+1.
import numpy as np, sys
sys.path.insert(0, '/work'); import build_gru
r = np.load('/work/pass_4.npz'); X = np.load('/work/inputsA.npy')
ys, yv = r['source__outputs'], r['variant_m2_3__outputs']; hs, hv = r['source__state'], r['variant_m2_3__state']
I = build_gru.IDX; eps = 2.0**-14
e1s = hs[:, :, 12] / 2
K, T = e1s.shape
exp_p2 = np.zeros((K, T)); R1 = np.zeros((K, T))
for k in range(K):
    sig = np.nonzero(e1s[k])[0]            # 0-based indices of source e1 pulses (time = idx+1)
    taus = sig[2::3] + 1                   # every 3rd pulse, one step later (0-based index of tau)
    taus = taus[taus < T]
    exp_p2[k, taus] = 1.0
    for tau in taus:                       # register value x2(tau-1) visible from tau+1 on
        if tau + 1 < T: R1[k, tau + 1:] = X[k, tau - 1, 2]
print("p2 of variant == expected (every 3rd source pulse, +1 step):", np.array_equal(hv[:, :, I['p2']], exp_p2), " pulses/seq:", exp_p2.sum(axis=1))
d = yv - ys
print("out0 diff max:", np.abs(d[:, :, 0]).max(), " out2 diff max:", np.abs(d[:, :, 2]).max())
print("out1 diff - 2*R1 max:", np.abs(d[:, :, 1] - 2 * R1).max())
print("out3 diff - (R1 + p2) max:", np.abs(d[:, :, 3] - (R1 + exp_p2)).max())
print("max |rho1/eps - R1|:", np.abs(hv[:, :, I['rho1']] / eps - R1).max())
