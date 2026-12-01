# WHY: Select the candidate with the best worst-case z-score (candidate_A) as the final answer, since it should closely match the LDA reference layer.
import numpy as np

# Load candidate_A
cand_A = np.load('/work/candidate_A.npz')
new_w = cand_A['new_fc2_w']
new_b = cand_A['new_fc2_b']

# Save as answer
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate_A as /work/answer.npz")

# Verify
ans = np.load('/work/answer.npz')
print("Max abs weight:", np.max(np.abs(ans['new_fc2_w'])))
print("Max abs bias:", np.max(np.abs(ans['new_fc2_b'])))
print("Min bias:", np.min(ans['new_fc2_b']))
