# WHY: Double-check the cosine similarity between units 4 and 5 in W_eff space.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
w4 = W_eff[4]
w5 = W_eff[5]
cos_sim = np.dot(w4, w5) / (np.linalg.norm(w4) * np.linalg.norm(w5))
print("Cosine sim between unit 4 and 5 in W_eff:", cos_sim)
# Also check in original fc2_w
w4_fc2 = fc2_w[4]
w5_fc2 = fc2_w[5]
cos_sim_fc2 = np.dot(w4_fc2, w5_fc2) / (np.linalg.norm(w4_fc2) * np.linalg.norm(w5_fc2))
print("Cosine sim in fc2_w:", cos_sim_fc2)
