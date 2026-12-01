# WHY: Verify the average candidate biases and compare with original biases.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

new_w_avg = np.zeros((K, 128))
new_b_avg = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_w_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b_avg[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

print("Average biases:", new_b_avg)
print("Sum of average biases:", np.sum(new_b_avg))
print("Original biases sum:", np.sum(fc2_b))
print("log(2)*10 =", 10*np.log(2))

# Also check the Gaussian model biases vs average
sigma2 = 0.1489
P = -0.0780
b_gauss = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    b_gauss[c] = 0.25*(fc2_b[i]+fc2_b[j]) + 0.5*P - 0.25*sigma2*np.dot(fc2_w[i], fc2_w[j]) + np.log(2)
print("Gaussian biases:", b_gauss)
print("Diff (avg - gauss):", new_b_avg - b_gauss)
