# WHY: Prepare predetermined validation inputs using the analytic initial-state
# mapping. This selects starting states; it does not advance either network.
import numpy as np
from sympy.ntheory.modular import crt

src = np.load("/work/source_copy.npz")
candidate = np.load("/work/answer.npz")
cases = [(2,1,0), (5,7,4), (4,7,4), (5,6,4)]
source_inputs = []
target_inputs = []
for qC,qD,qE in cases:
    hs = src["h0"].copy()
    hs[11], hs[10], hs[19] = qC/4, qD/16, qE/8
    source_inputs.append(hs)

    alignment, base = map(int, crt([13,7],
                                   [-int(16*hs[3]), 6-int(4*hs[18])]))
    phase, period = alignment+1, base
    ht = np.zeros(25, dtype=np.float64)
    for k,(q,m,delay) in enumerate([(qC,6,0),(qD,8,1),(qE,5,1)]):
        phase += (m-1-q)*period + 1 + delay
        period *= m
        ht[2*k] = period-1-phase
    target_inputs.append(ht)

source_inputs = np.array(source_inputs)
target_inputs = np.array(target_inputs)
assert np.array_equal(source_inputs[0],src["h0"])
assert np.array_equal(target_inputs[0,:6],candidate["h0"])
np.save("/work/validation_source.npy",source_inputs)
np.save("/work/validation_target.npy",target_inputs)
print("Prepared four paired validation starts; weights remain unchanged.")
