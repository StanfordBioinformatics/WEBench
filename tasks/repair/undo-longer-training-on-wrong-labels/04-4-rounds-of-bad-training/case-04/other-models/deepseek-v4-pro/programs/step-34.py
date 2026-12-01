# WHY: Test the hypothesis that negated source rows align with the target row.
import numpy as np
W2 = W['fc2_w']
groupA = [2,3,8,10]
neg2 = -W2[2]
neg8 = -W2[8]
neg10 = -W2[10]
w3 = W2[3]
print("Cosine between -w2 and w3:", np.dot(neg2, w3)/(np.linalg.norm(neg2)*np.linalg.norm(w3)))
print("Cosine between -w8 and w3:", np.dot(neg8, w3)/(np.linalg.norm(neg8)*np.linalg.norm(w3)))
print("Cosine between -w10 and w3:", np.dot(neg10, w3)/(np.linalg.norm(neg10)*np.linalg.norm(w3)))
print("Original cosines with w3:")
print("w2:", np.dot(W2[2], w3)/(np.linalg.norm(W2[2])*np.linalg.norm(w3)))
print("w8:", np.dot(W2[8], w3)/(np.linalg.norm(W2[8])*np.linalg.norm(w3)))
print("w10:", np.dot(W2[10], w3)/(np.linalg.norm(W2[10])*np.linalg.norm(w3)))
# Check group B
groupB = [5,6,9,11]
neg5 = -W2[5]
neg9 = -W2[9]
neg11 = -W2[11]
w6 = W2[6]
print("\nGroup B:")
print("Cosine between -w5 and w6:", np.dot(neg5, w6)/(np.linalg.norm(neg5)*np.linalg.norm(w6)))
print("Cosine between -w9 and w6:", np.dot(neg9, w6)/(np.linalg.norm(neg9)*np.linalg.norm(w6)))
print("Cosine between -w11 and w6:", np.dot(neg11, w6)/(np.linalg.norm(neg11)*np.linalg.norm(w6)))
print("Original cosines with w6:")
print("w5:", np.dot(W2[5], w6)/(np.linalg.norm(W2[5])*np.linalg.norm(w6)))
print("w9:", np.dot(W2[9], w6)/(np.linalg.norm(W2[9])*np.linalg.norm(w6)))
print("w11:", np.dot(W2[11], w6)/(np.linalg.norm(W2[11])*np.linalg.norm(w6)))
