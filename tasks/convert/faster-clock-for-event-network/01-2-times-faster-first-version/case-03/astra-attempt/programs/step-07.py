# WHY: Prepare independent validation inputs and map their clock parameters
# analytically; do not advance either network or fit anything to measured outputs.
import numpy as np
from sympy.ntheory.modular import crt

source_rows = []
target_rows = []
for clock9_initial, count5_initial, count6_initial in [(4,0,5), (3,4,5)]:
    source_initial = np.array(W["h0"], dtype=np.float64)
    source_initial[4] = 8 * clock9_initial
    source_initial[10] = count5_initial / 16
    source_initial[15] = 8 * count6_initial

    clock10_phase = 9 - int(source_initial[17]/8)
    delayed11_phase = 11 - int(4*source_initial[11])
    and_phase, and_period = map(int, crt([10,11],
                                         [clock10_phase,delayed11_phase]))
    upstream_phase = and_phase + 1
    event5_phase = upstream_phase + 1 + (4-count5_initial)*and_period
    event6_phase = event5_phase + 2 + (5-count6_initial)*550
    conjunction_phase, conjunction_period = map(
        int, crt([9,550], [8-clock9_initial,event5_phase+1]))
    lower = max(8-clock9_initial, event5_phase+1)
    if conjunction_phase < lower:
        conjunction_phase += (
            (lower-conjunction_phase+conjunction_period-1)//conjunction_period
        ) * conjunction_period
    conjunction_phase += 1

    target_initial = np.zeros(21, dtype=np.float64)
    for x,L,phase in [(0,275,event5_phase),
                       (2,1650,event6_phase),
                       (4,2475,conjunction_phase)]:
        assert phase % 2 == 0
        target_initial[x] = L-1-phase//2
        assert 0 <= target_initial[x] <= L-2
    source_rows.append(source_initial)
    target_rows.append(target_initial)

np.save("/work/source_validation_inputs.npy", np.stack(source_rows))
np.save("/work/target_validation_inputs.npy", np.stack(target_rows))
print("Prepared two independent starting-state pairs; answer.npz unchanged.")
