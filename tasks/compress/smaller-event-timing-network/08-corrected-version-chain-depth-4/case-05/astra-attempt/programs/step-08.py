# WHY: Construct paired alternative inputs via the stated counter-to-clock
# coordinate map, without evaluating any network or using measured outputs.
import numpy as np
S = np.load("/work/source_weights.npz")
C = np.load("/work/clock_parameters.npz")
periods = C["periods"]
base_phi = int(C["phases"][0])
Pz = int(periods[0])
Pu, Pv, Pw, Pq = 5*Pz, 6*5*Pz, 5*6*5*Pz, 6*5*6*5*Pz
assert np.array_equal(periods, [Pz,Pq,Pu,Pw])

# Freely chosen initial counts (u,v,w,q); all pulse coordinates start at zero.
counts = [(4,5,4,5),(3,5,4,5),(2,5,4,5),(1,5,4,5),
          (0,5,4,5),(4,4,4,5),(4,3,4,5),(4,1,4,5)]
source_inputs, target_inputs = [], []
for ru,rv,rw,rq in counts:
    hs = S["h0"].copy()
    hs[9] = 2*ru
    hs[18] = rv/32
    hs[1] = rw/32
    hs[3] = rq
    phiu = base_phi + (5-ru-1)*Pz + 1
    phiv = phiu + (6-rv-1)*Pu + 1
    phid = phiv + 1
    phiw = phid + (5-rw-1)*Pv + 1
    phiq = phiw + (6-rq-1)*Pw + 1
    phases = np.array([base_phi,phiq,phiu,phiw])
    assert np.all(phases > 0) and np.all(phases < periods)
    ht = np.zeros(25, dtype=np.float64)
    ht[:8:2] = periods-1-phases
    source_inputs.append(hs)
    target_inputs.append(ht)
np.save("/work/alternative_source_inputs.npy", np.array(source_inputs))
np.save("/work/alternative_target_inputs.npy", np.array(target_inputs))
print("Prepared", len(counts), "paired alternative inputs; answer.npz unchanged.")
