# WHY: Measure the average logit difference between source on orig and answer on cam for batch 0-15,
# then adjust fc2_b to subtract that bias.
import numpy as np

pass9 = np.load('/work/pass_9.npz')
src_logits = pass9['source__outputs']  # (16, 12)
pass12 = np.load('/work/pass_12.npz')
ans_logits = pass12['answer__outputs']  # (16, 12)

diff = ans_logits - src_logits  # difference (candidate - source) per image
mean_diff = np.mean(diff, axis=0)  # average over 16 images
print("Mean diff (ans - src):", mean_diff)

# Load current answer
ans = np.load('/work/answer.npz')
fc2_w = ans['fc2_w'].copy()
fc2_b = ans['fc2_b'].copy()
# New fc2_b = old_fc2_b - mean_diff  (so that candidate logits become closer to source logits on average)
new_fc2_b = fc2_b - mean_diff
print("Old fc2_b:", fc2_b)
print("New fc2_b:", new_fc2_b)

# Create new candidate with adjusted fc2_b
answer_new = {}
for name in ans.files:
    if name == 'fc2_b':
        answer_new[name] = new_fc2_b
    else:
        answer_new[name] = ans[name]
np.savez('/work/answer_adj.npz', **answer_new)
print("Saved answer_adj.npz")
