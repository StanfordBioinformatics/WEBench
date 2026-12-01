# WHY: Construct weights by analytic counter composition and modular re-clocking,
# not by network execution or fitting. Also prepare independent validation inputs.
import numpy as np
from sympy.ntheory.modular import crt

src = np.load("/work/source_weights.npz")
rate = int(W["rate"][0])
alpha = int(src["h0"][18] / 4)
beta = int(src["h0"][4] / 4)
initial_count5 = int(src["h0"][6] / 32)
initial_count7 = int(src["h0"][8] / 2)

# Structural invariant:
# Root clocks have p = 1 iff q = P-1.
# d7 is a one-step-delayed p7, and event' = ReLU(d7+p11-1).
# An N-event counter with initial count A emits on incoming event N-A,
# then every N incoming events, with one recurrent-step latency.
event_phase, event_period = map(int, crt([7, 11], [8-alpha, 11-beta]))
period5 = 5 * event_period
period7 = 7 * period5
periods = np.array([period7, period7, event_period, period5], dtype=np.int64)

def phase_transform(count5, count7):
    assert 0 <= count5 < 5 and 0 <= count7 < 7
    phase5 = event_phase + (5-count5-1)*event_period + 1
    phase7 = phase5 + (7-count7-1)*period5 + 1
    source_phases = np.array(
        [phase7, phase7+1, event_phase, phase5], dtype=np.int64)
    assert np.all((source_phases > 0) & (source_phases < periods))
    target_phases = np.array([
        int(s) * pow(rate, -1, int(p)) % int(p)
        for s, p in zip(source_phases, periods)
    ], dtype=np.int64)
    assert np.all((rate*target_phases-source_phases) % periods == 0)
    return source_phases, target_phases

def initial_clock_parameters(target_phases):
    h = np.zeros(8, dtype=np.float64)
    h[0::2] = (periods-1-target_phases) % periods
    h[1::2] = (target_phases == 0)
    return h

source_phases, target_phases = phase_transform(initial_count5, initial_count7)
TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
for j, P in enumerate(periods):
    i = 2*j
    TW[i:i+2, i] = 1
    TW[i:i+2, i+1] = -int(P)
    Tb[i:i+2] = [1, 3-int(P)]
    TV[j, i+1] = [1, 3, 3, 3][j]

Th0 = initial_clock_parameters(target_phases)
np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=src["c"].copy(), h0=Th0)

# These are new supplied initial states, not states obtained by rolling out
# either network. Their corresponding clock phases use the same fixed,
# weight-derived parameter transformation.
probe_counts = [(initial_count5, initial_count7), (4, 6), (1, 6), (3, 3)]
source_inputs, target_inputs = [], []
for a, b in probe_counts:
    sh = src["h0"].copy()
    sh[6], sh[8] = 32*a, 2*b
    _, tp = phase_transform(a, b)
    th = np.zeros(19, dtype=np.float64)
    th[:8] = initial_clock_parameters(tp)
    source_inputs.append(sh)
    target_inputs.append(th)
np.save("/work/source_probes.npy", np.array(source_inputs))
np.save("/work/target_probes.npy", np.array(target_inputs))

print("Periods:", periods)
print("Source phase parameters:", source_phases)
print("Re-clocked phase parameters:", target_phases)
print("Target h0:", Th0)
print("W:\n", TW)
print("b:", Tb)
print("V:\n", TV)
print("c:", src["c"])
print("Wrote answer.npz and four paired validation inputs.")
