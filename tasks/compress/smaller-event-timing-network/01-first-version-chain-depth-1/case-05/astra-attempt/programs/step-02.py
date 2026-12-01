# WHY: Construct a narrower network by an analytic clock/phase transformation
# of the supplied weights, without evaluating any network trajectory.
import numpy as np
from sympy.ntheory.modular import solve_congruence
import json

S = W
sw, sb, sh = S["W"], S["b"], S["h0"]

# Normalized source clock coordinates:
# A: x = 4*h[5]+1, p = h[1]/4
# B: x = h[4]/32+1, p = h[3]/32
# C: x = h[11]/4+1, p = h[9]
# Each has x' = x-P*p+1, p' = relu(x-P*p-(P-2))
# on the invariant integer-clock domain 1 <= x <= P.
PA = int(-sw[1, 1])
PB = int(-sw[3, 3])
PC = int(-sw[9, 9])
phaseA = PA - int(4*sh[5] + 1)
phaseB = PB - int(sh[4]/32 + 1)
phaseC = PC - int(sh[11]/4 + 1)

# B/C coincidence, followed by the source's event delay.
bc_phase, bc_period = map(int, solve_congruence((phaseB, PB), (phaseC, PC)))

# The accumulator counts event pulses, with normalized preload h[8]/16.
K = int(-sw[15, 15])
preload = int(sh[8]/16)
rare_period = K * bc_period
rare_phase = bc_phase + 2 + (K-preload-1)*bc_period
assert 0 <= rare_phase < rare_period

# h[0]/16 is A's peak pulse delayed once.
a_delayed_phase = (phaseA+1) % PA
joint_phase, joint_period = map(int, solve_congruence(
    (a_delayed_phase, PA), (rare_phase, rare_period)
))

# Desired clock phases include the source's output-path delays.
specs = [
    (rare_period, rare_phase),
    (bc_period, (bc_phase+2) % bc_period),
    (joint_period, (joint_phase+1) % joint_period),
]

tw = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4, 8), dtype=np.float64)
tc = np.array([0., -2., 2., 1.], dtype=np.float64)
th = np.zeros(8, dtype=np.float64)

for k, (period, phase) in enumerate(specs):
    x, p = 2*k, 2*k+1
    tw[x, x] = 1
    tw[x, p] = -period
    tb[x] = 1
    tw[p, x] = 1
    tw[p, p] = -period
    tb[p] = 2-period
    th[x] = period-phase
    th[p] = int(phase == 0)

# One-step delay for the fourth output; the eighth unit is unused.
tw[6, 5] = 1
tv[0, 1] = 1
tv[1, 3] = 4
tv[2, 5] = 3
tv[3, 6] = 3

np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=tc, h0=th)
np.save("/work/source_start.npy", np.asarray(sh).reshape(1, 18))
target_start = np.zeros((1, 18), dtype=np.float64)
target_start[0, :8] = th
np.save("/work/target_start.npy", target_start)
with open("/work/design.json", "w") as f:
    json.dump({"clock_specs": specs, "source_periods": [PA, PB, PC],
               "accumulator_modulus": K}, f)
print("Constructed clock periods:", [s[0] for s in specs])
print("Target initial state:", th)
print("Saved /work/answer.npz and EXECUTE starting-state files.")
