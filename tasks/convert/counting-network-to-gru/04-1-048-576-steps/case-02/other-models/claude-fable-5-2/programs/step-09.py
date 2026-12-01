# WHY: Analyze EXECUTE pass 2 (returned gates/states only): exact saturation of gates in the answer, and the second-counter / register-1 mechanism exercised in the mod-3 variant (its c2, p2, rho1 units have the same weights as the answer).
import numpy as np, sys
sys.path.insert(0, '/work'); import build_gru
np.set_printoptions(linewidth=220, precision=8)
r = np.load('/work/pass_2.npz')
I = build_gru.IDX; H = 51
X = np.load('/work/inputsA.npy')
eps = 2.0**-14
P2 = build_gru.counter_params(69)
for name, M1 in [('answer', 139), ('variant_m3', 3)]:
    h = r[name + '__state']; z = r[name + '__update_gate']; rg = r[name + '__reset_gate']; n = r[name + '__new_gate']; y = r[name + '__outputs']
    P1 = build_gru.counter_params(M1)
    print("=====", name)
    others = [u for u in range(H) if u not in (I['c1'], I['c2'])]
    print(" z distinct (all units except c1,c2):", np.unique(z[:, :, others]))
    print(" z distinct c1:", np.unique(z[:, :, I['c1']]), " expected zeta", P1['zeta'])
    print(" z distinct c2:", np.unique(z[:, :, I['c2']]), " expected zeta", P2['zeta'])
    print(" r distinct (all units):", np.unique(rg))
    dig = [I['s'], I['s2']] + list(range(2, 18)) + [I['p1'], I['p2']]
    print(" digital state values:", np.unique(h[:, :, dig]), " new_gate on digital:", np.unique(n[:, :, dig]))
    p1 = h[:, :, I['p1']]; p2 = h[:, :, I['p2']]; c2 = h[:, :, I['c2']]
    print(" p1 pulses/seq:", p1.sum(axis=1), " p2 pulses/seq:", p2.sum(axis=1))
    # consecutive p1 pulses?
    print(" any consecutive p1 pulses:", bool(np.any(p1[:, 1:] * p1[:, :-1] > 0)))
    ok_p2 = True; ok_c2 = 0.0; ok_rho = True; maxreg = 0.0; nload = 0
    for k in range(h.shape[0]):
        cnt = 0   # second-counter index inferred from returned p1/p2 activations
        for t in range(h.shape[1]):   # t is 0-based index of step t+1
            p1_prev = p1[k, t - 1] if t > 0 else 0.0
            p2_prev = p2[k, t - 1] if t > 0 else 0.0
            exp_p2 = 1.0 if (p1_prev == 1.0 and cnt == 68) else 0.0
            if p2_prev == 1.0: cnt = 0 + int(p1_prev)
            else: cnt = cnt + int(p1_prev)
            if p2[k, t] != exp_p2: ok_p2 = False
            ok_c2 = max(ok_c2, abs(c2[k, t] - (1 - P2['zeta'] ** cnt)))
            # register 1
            rho_prev = h[k, t - 1, I['rho1']] if t > 0 else 0.0
            if p2_prev == 1.0:
                nload += 1
                want = np.tanh(h[k, t - 1, I['d0'] + 1])
                if h[k, t, I['rho1']] != want: ok_rho = False
                # semantic: value should be eps*x2 at source time tau-1, tau = (t-1)+1 -> index t-2
                maxreg = max(maxreg, abs(h[k, t, I['rho1']] / eps - X[k, t - 2, 2]))
            else:
                if h[k, t, I['rho1']] != rho_prev: ok_rho = False
    print(" p2 fires exactly on every 69th p1 pulse (one step later):", ok_p2)
    print(" max |c2 - (1 - zeta2^count)|:", ok_c2)
    print(" rho1 exact hold / load-from-tanh(d1):", ok_rho, " loads:", nload, " max |rho1/eps - x2(tau-1)|:", maxreg)
    # exact holds of rho0, rho2
    rho0 = h[:, :, I['rho0']]
    print(" rho0 constant from t>=2:", bool(np.all(rho0[:, 1:] == rho0[:, 1:2])), " rho0(1)==0:", bool(np.all(rho0[:, 0] == 0)),
          " max |rho0/eps - x2(1)|:", np.abs(rho0[:, 1] / eps - X[:, 0, 2]).max())
    print(" unused units all zero:", bool(np.all(h[:, :, 34:] == 0)))
    c2vals = np.unique(c2)
    print(" number of distinct c2 levels:", len(c2vals), " max:", c2vals.max())
