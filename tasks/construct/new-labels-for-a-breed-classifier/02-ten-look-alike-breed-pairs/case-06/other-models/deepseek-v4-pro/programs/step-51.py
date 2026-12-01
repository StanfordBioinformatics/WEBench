# WHY: Compare centered biases of avg, gauss2, and avg_optb to see differences in decision boundaries.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# Avg+log2 biases
b_avg = np.array([0.68902455, 0.6532192, 0.74205306, 0.66764117, 0.79042463, 0.72765611, 0.66422973, 0.78951586, 0.6429652, 0.69367866])
# Gauss2 biases
b_gauss2 = np.array([0.62796719, 0.62488296, 0.67372002, 0.62434493, 0.69038136, 0.65589872, 0.64207508, 0.69857632, 0.6219737, 0.6332872])
# avg_optb biases
b_opt = np.array([0., 0.02381385, 0.11409426, 0.01709656, 0.1032991, -0.00186628, 0.0577556, 0.06206591, 0.03743943, -0.00304648])

# Center by subtracting mean
b_avg_c = b_avg - np.mean(b_avg)
b_gauss2_c = b_gauss2 - np.mean(b_gauss2)
b_opt_c = b_opt - np.mean(b_opt)

print("Centered biases:")
print("avg:     ", b_avg_c)
print("gauss2:  ", b_gauss2_c)
print("avg_optb:", b_opt_c)

# Differences between centered biases
print("\nDifference (gauss2 - avg):", b_gauss2_c - b_avg_c)
print("Difference (avg_optb - avg):", b_opt_c - b_avg_c)
# The decision boundaries depend on the relative biases. If these differences are small, predictions will be similar.
