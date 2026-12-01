# WHY: Design probe sequences to map delay line, counters, and sample-hold
import numpy as np

# We'll create multiple sequences in one batch (up to 16)
# Each sequence length up to 4096. Let's use T=200 to see transients.
T = 200
k = 8

seqs = []

# Common: use signs (1,1) which seem to "freeze" some counters? Actually from pass_5, seq3 (1,1) gave constant outputs after t=3? Wait, seq3 output3 went: 2,0,0,0,0,... So it stabilized. But unit 32 went to 1 and stayed. So (1,1) seems to put automaton in a state where counters don't increment? Let's check: in seq3, unit 32 was 1 at t=2 and stayed 1. In seq2 (1,-1), unit 32 incremented every step. So (1,1) might be a "hold" state for counter? Actually seq2 had (1,-1) and unit 32 incremented continuously. Seq0 (-1,-1) had unit 32 incrementing slowly. Seq1 (-1,1) had unit 32 incrementing with a pattern. So the signs control the counting rate.

# Let's create sequences with x[2] pulse at different times, all with (1,1) signs (to simplify).
for delay in [0, 1, 2, 3, 4, 5, 6, 7]:  # pulse at step t (0-indexed)
    seq = np.zeros((T, 3))
    seq[:, 0] = 1
    seq[:, 1] = 1
    seq[delay, 2] = 0.5  # positive pulse
    seqs.append(seq)

inputs = np.array(seqs)  # [8, 200, 3]
print("Inputs shape:", inputs.shape)
np.save('/work/probe_delay_pulse.npy', inputs)
