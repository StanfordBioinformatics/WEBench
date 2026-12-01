# WHY: Compute agreement for candidate_linear_map on simple y_batch and synth_y_zero.
import numpy as np

# Simple test
pass1 = np.load('/work/pass_1.npz')['source__outputs']
pass20 = np.load('/work/pass_20.npz')['candidate_linear_map__outputs']
cls_p1 = np.argmax(pass1, axis=1)
cls_c1 = np.argmax(pass20, axis=1)
print("Simple test: source p:", cls_p1, "candidate lm:", cls_c1, "agree:", np.mean(cls_p1==cls_c1))

# Synth test
pass3 = np.load('/work/pass_3.npz')['source__outputs']  # clean
# We need candidate_linear_map on synth_y_zero. We haven't run that yet. We'll do it next.
print("Need candidate on synth_y_zero")
