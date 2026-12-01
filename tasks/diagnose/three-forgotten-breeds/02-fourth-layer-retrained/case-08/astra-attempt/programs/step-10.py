# WHY: Save the inferred three-breed mask in the required format without modifying any network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[12,13,15]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print("Selected: 12 Siamese; 13 Sphynx; 15 Yorkshire Terrier")
