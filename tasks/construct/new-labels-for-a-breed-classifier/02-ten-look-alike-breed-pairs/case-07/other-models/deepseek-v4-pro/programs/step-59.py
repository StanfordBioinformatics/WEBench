# WHY: Copy the simple candidate to /work/answer.npz for final submission.
import numpy as np

# The simple candidate is stored in /work/answer_h0.npz (identical to simple)
simple = np.load('/work/answer_h0.npz')
np.savez('/work/answer.npz', new_fc2_w=simple['new_fc2_w'], new_fc2_b=simple['new_fc2_b'])
print("Set /work/answer.npz to simple candidate.")
