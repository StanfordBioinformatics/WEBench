# WHY: Compute agreement for candidate_linear_map on big_yn_0 vs source on big_p_0 (holdout set, not used in training).
import numpy as np

pass24 = np.load('/work/pass_24.npz')['source__outputs']  # source on big_p_0
pass23 = np.load('/work/pass_23.npz')['candidate_linear_map__outputs']  # candidate on big_yn_0

cls_p = np.argmax(pass24, axis=1)
cls_c = np.argmax(pass23, axis=1)
print("Source on big_p_0 classes:", cls_p)
print("Candidate on big_yn_0 classes:", cls_c)
print("Agreement:", np.mean(cls_p == cls_c))
print("Number agree:", np.sum(cls_p == cls_c))
