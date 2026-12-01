# WHY: Perform interval propagation through each network to get bounds on outputs, using float64.
import numpy as np

# Load weights
A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def interval_forward(W_list, b_list, input_low, input_high):
    # W_list: [W1, W2, W3, W4] where W4 is (1, 256)
    # b_list: [b1, b2, b3, b4]
    # input_low, input_high: shape (16,)
    low = input_low.copy()
    high = input_high.copy()
    for l, (W, b) in enumerate(zip(W_list, b_list)):
        # Pre-activation: z = W @ h + b
        # h is either input or previous layer output
        # For each neuron j, z_j = sum_i W[j,i] * h_i + b_j
        # We need min and max of this linear expression given h_i in [low_i, high_i]
        # Since h_i are independent intervals, min = b_j + sum_i (W[j,i] * (low_i if W[j,i]>0 else high_i))
        # max = b_j + sum_i (W[j,i] * (high_i if W[j,i]>0 else low_i))
        # We can compute with matrix operations:
        # pos_W = W * (W > 0), neg_W = W * (W < 0)
        pos_W = np.maximum(W, 0)
        neg_W = np.minimum(W, 0)
        z_low = b + pos_W @ low + neg_W @ high
        z_high = b + pos_W @ high + neg_W @ low
        if l < 3:  # hidden layers: apply ReLU
            # ReLU: output = max(0, z). Interval: [max(0, z_low), max(0, z_high)]
            low = np.maximum(0, z_low)
            high = np.maximum(0, z_high)
        else:  # output layer: no ReLU
            low = z_low
            high = z_high
    return low, high

input_low = np.full(16, -1.0)
input_high = np.full(16, 1.0)

W_list_A = [A_W1, A_W2, A_W3, A_W4]
b_list_A = [A_b1, A_b2, A_b3, A_b4]
W_list_B = [B_W1, B_W2, B_W3, B_W4]
b_list_B = [B_b1, B_b2, B_b3, B_b4]

yA_low, yA_high = interval_forward(W_list_A, b_list_A, input_low, input_high)
yB_low, yB_high = interval_forward(W_list_B, b_list_B, input_low, input_high)

print("Interval y_A:", yA_low, yA_high)
print("Interval y_B:", yB_low, yB_high)

diff_low = yA_low - yB_high
diff_high = yA_high - yB_low
print("Interval for y_A - y_B:", diff_low, diff_high)
