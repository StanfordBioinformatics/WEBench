# WHY: Revert to the simple candidate (average weights, bias + log(2)) and save as /work/answer.npz.
import numpy as np

# Load the simple candidate from answer_h0.npz (which is identical to simple)
simple = np.load('/work/answer_h0.npz')
np.savez('/work/answer.npz', new_fc2_w=simple['new_fc2_w'], new_fc2_b=simple['new_fc2_b'])
print("Reverted to simple candidate.")
