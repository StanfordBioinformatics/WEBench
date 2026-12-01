# WHY: Verify that the current answer (candidate_A) produces the same outputs as previously computed for candidate_A on sample inputs.
import numpy as np

# Load pass_5 (candidate_A on sample_inputs.npy)
data5 = np.load('/work/pass_5.npz')
cand_A_sample = data5['candidate_A__outputs']

# Load current answer on sample inputs: we don't have a pass for that. Let's run it.
# But we can just check that answer.npz matches candidate_A.npz.
ans = np.load('/work/answer.npz')
cand_A = np.load('/work/candidate_A.npz')

print("Weights equal:", np.allclose(ans['new_fc2_w'], cand_A['new_fc2_w']))
print("Biases equal:", np.allclose(ans['new_fc2_b'], cand_A['new_fc2_b']))
