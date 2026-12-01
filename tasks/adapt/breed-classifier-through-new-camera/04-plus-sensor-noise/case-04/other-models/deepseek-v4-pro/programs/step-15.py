# WHY: Load previous pass results and compute argmax agreement.
import numpy as np

# Load source outputs on synth_p (pass 3)
pass3 = np.load('/work/pass_3.npz')
source_on_p = pass3['source__outputs']  # shape (16, 12)
print("source_on_p shape:", source_on_p.shape)

# Load candidate_color_only outputs on synth_y_zero (pass 4)
pass4 = np.load('/work/pass_4.npz')
cand_color_on_y = pass4['candidate_color_only__outputs']
print("cand_color_on_y shape:", cand_color_on_y.shape)

# Compute argmaxes
source_class = np.argmax(source_on_p, axis=1)
cand_class = np.argmax(cand_color_on_y, axis=1)
print("Source classes:", source_class)
print("Candidate classes:", cand_class)
print("Agreement:", np.mean(source_class == cand_class))
