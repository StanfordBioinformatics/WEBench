# WHY: Analyze EXECUTE pass 3 (returned arrays only): output agreement on 8 fresh law-following sequences, state-level agreement of pulses/levels/registers with the source's own units.
import numpy as np, sys
sys.path.insert(0, '/work'); import build_gru
r = np.load('/work/pass_3.npz')
ys, yc = r['source__outputs'], r['answer__outputs']; hs, hc = r['source__state'], r['answer__state']
I = build_gru.IDX; eps = 2.0**-14
d = np.abs(ys - yc)
print("max abs diff:", d.max(), " per output:", d.max(axis=(0, 1)), " per seq:", d.max(axis=1).max(axis=1))
print("first 3 steps max diff:", d[:, :3].max(), " first 16 steps:", d[:, :16].max())
e1s = hs[:, :, 12] / 2; n1s = hs[:, :, 33] * 16; n2s = hs[:, :, 27] / 16
print("p1 == e1:", np.array_equal(hc[:, :, I['p1']], e1s), " pulses:", e1s.sum(axis=1))
P1 = build_gru.counter_params(139); P2 = build_gru.counter_params(69)
print("max |c1 - (1-zeta^n1)|:", np.abs(hc[:, :, I['c1']] - (1 - P1['zeta'] ** n1s)).max(), " max |c2 - (1-zeta2^n2)|:", np.abs(hc[:, :, I['c2']] - (1 - P2['zeta'] ** n2s)).max())
# source register 2 (units 15,43,38,51 normalized) vs candidate rho2
R2s = hs[:, :, 15] * 4 - hs[:, :, 43] / 4 + hs[:, :, 38] / 8 - hs[:, :, 51] / 16
print("max |rho2/eps - R2_source|:", np.abs(hc[:, :, I['rho2']] / eps - R2s).max())
R0s = hs[:, :, 32] / 2 - hs[:, :, 13] * 2 + hs[:, :, 1] / 4 - hs[:, :, 35] * 2
print("max |rho0/eps - R0_source|:", np.abs(hc[:, :, I['rho0']] / eps - R0s).max())
Gs = hs[:, :, 39] / 16 - hs[:, :, 3] * 2
print("max |g/eps - G_source|:", np.abs(hc[:, :, I['g']] / eps - Gs).max())
print("source e2 max:", hs[:, :, 21].max(), " source R1 units max:", np.abs(hs[:, :, [8, 9, 29, 17]]).max(), " cand p2 max:", hc[:, :, I['p2']].max(), " rho1 max:", np.abs(hc[:, :, I['rho1']]).max())
