# WHY: Compare EXECUTE results only, and construct paired diagnostic inputs
# using the already-declared coordinate mapping, without network evaluation.
import numpy as np

s = np.load("/work/pass_1.npz")["source__outputs"]
t = np.load("/work/pass_2.npz")["answer__outputs"]
print("Passes 1-2 maximum absolute error:", np.max(np.abs(s-t)))
print("Per-output maximum error:", np.max(np.abs(s-t), axis=(0,1)))
print("Exactly equal:", np.array_equal(s,t))
for j in range(4):
    print("Observed source output", j, "values:", np.unique(s[...,j]))

source = np.load("/work/source_weights_copy.npz")
candidate = np.load("/work/answer.npz")
source_inputs = np.repeat(source["h0"][None, :], 8, axis=0)
candidate_inputs = np.zeros((8, 21), dtype=np.float64)
candidate_inputs[:, :6] = candidate["h0"]
for i in range(8):
    # Independently chosen valid counter coordinates, not trajectory states.
    source_inputs[i, 7] = 8*i
    source_inputs[i, 18] = 6/8
    candidate_inputs[i, 2] = i
    candidate_inputs[i, 4] = 6
np.save("/work/source_counter_probes.npy", source_inputs)
np.save("/work/target_counter_probes.npy", candidate_inputs)
