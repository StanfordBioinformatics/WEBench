# WHY: Compare predictions of different candidates on sample inputs, and design a better candidate using add-logits strategy.
import numpy as np

data = np.load('/work/pass_2.npz')  # has source and candidate_v1 outputs on 8 samples
source_out = data['source__outputs']  # (8,20)
cand1_out = data['candidate_v1__outputs']  # candidate_v1 was the M-matrix with -1000 bias, but we didn't save that correctly? Actually we saved candidate_v1.npz earlier.

# Load pass_3 data for avg and keep
data3 = np.load('/work/pass_3.npz')
avg_out = data3['candidate_avg__outputs']
keep_out = data3['candidate_keep__outputs']

print("Source predictions:", np.argmax(source_out, axis=1))
print("Candidate_v1 predictions:", np.argmax(cand1_out, axis=1))
print("Candidate_avg predictions:", np.argmax(avg_out, axis=1))
print("Candidate_keep predictions:", np.argmax(keep_out, axis=1))

# For each sample, show the logits for the 10 target classes
targets = [1,19,3,14,18,11,13,8,0,6]
print("\nTarget classes logits for first sample:")
print("Class: ", targets)
print("Source:", source_out[0][targets])
print("Avg:   ", avg_out[0][targets])
print("Keep:  ", keep_out[0][targets])
