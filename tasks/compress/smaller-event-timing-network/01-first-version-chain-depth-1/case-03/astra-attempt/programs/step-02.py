# WHY: Construct an algebraic clock compression from the source weights,
# and prepare initial-state inputs for EXECUTE. No network is run here.
import numpy as np

A = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)

# State: [joint_phase, coincidence, event_count, event_pulse, delayed_pulse, unused].
# Period-182 clock: phase in {0,...,181}, coincidence = relu(phase-180).
A[0, 0], A[0, 1], b[0] = 1, -182, 1
A[1, 0], A[1, 1], b[1] = 1, -182, -179

# Seven-event accumulator and its threshold pulse.
A[2, 1], A[2, 2], A[2, 3] = 1, 1, -7
A[3, 1], A[3, 2], A[3, 3], b[3] = 1, 1, -7, -6

# One-step pulse delay.
A[4, 3] = 1

V = np.zeros((4, 6), dtype=np.float64)
V[0, 3] = 4
V[1, 1] = 2
V[2, 4] = 3
c = np.array([-1, 1, 0, -1], dtype=np.float64)

s0 = np.asarray(W["h0"])
phase13 = int(s0[13])
phase14 = int(s0[7] / 16)
joint_residue = phase13 + 13 * ((phase13 - phase14) % 14)
phase0 = (joint_residue - 2) % 182
h0 = np.array([
    phase0, s0[11] / 4, s0[1] / 16,
    8 * s0[12], s0[0] / 2, 0
], dtype=np.float64)

np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h0)
np.save("/work/source_initial.npy", s0[None, :])
candidate_input = np.zeros((1, 14), dtype=np.float64)
candidate_input[0, :6] = h0
np.save("/work/candidate_initial.npy", candidate_input)
print("Target initial state:", h0)
print("W:\n", A)
print("b:", b)
print("V:\n", V)
print("c:", c)
