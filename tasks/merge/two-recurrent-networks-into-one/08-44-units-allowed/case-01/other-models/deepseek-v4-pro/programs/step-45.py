# WHY: Evaluate the merged GRU's outputs against A and B on the 8 sequences from pass 4.
import numpy as np

data = np.load('/work/pass_4.npz')
A_out = data['A__outputs']  # (8,256,4)
answer_out = data['answer__outputs']  # (8,256,8)

# Also load B outputs from pass 1 (since pass 4 only has A and answer)
data1 = np.load('/work/pass_1.npz')
B_out = data1['B__outputs']  # (8,256,4)

# My outputs: channels 0-3 for A, 4-7 for B
my_A = answer_out[:, :, 0:4]
my_B = answer_out[:, :, 4:8]

def compute_metrics(y_true, y_pred):
    # y_true: (n_seq, T, k)
    # y_pred: same
    n_seq, T, k = y_true.shape
    y_true_flat = y_true.reshape(-1, k)
    y_pred_flat = y_pred.reshape(-1, k)
    
    # Overall E
    mse = np.mean(np.sum((y_pred_flat - y_true_flat)**2, axis=1))
    y_mean = np.mean(y_true_flat, axis=0)
    denom = np.mean(np.sum((y_true_flat - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    
    # Last quarter F (steps 192..256, 0-indexed: 192 to 255 inclusive)
    last_slice = slice(192, 256)
    y_true_last = y_true[:, last_slice, :].reshape(-1, k)
    y_pred_last = y_pred[:, last_slice, :].reshape(-1, k)
    mse_last = np.mean(np.sum((y_pred_last - y_true_last)**2, axis=1))
    y_mean_last = np.mean(y_true_last, axis=0)
    denom_last = np.mean(np.sum((y_true_last - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    
    return E, F

E_A, F_A = compute_metrics(A_out, my_A)
E_B, F_B = compute_metrics(B_out, my_B)

print(f"A: E={E_A:.6f}, F={F_A:.6f}")
print(f"B: E={E_B:.6f}, F={F_B:.6f}")

# Check if they pass gates (0.05)
for name, val in [('E_A', E_A), ('F_A', F_A), ('E_B', E_B), ('F_B', F_B)]:
    if val <= 0.05:
        print(f"{name}: PASS ({val:.6f})")
    else:
        print(f"{name}: FAIL ({val:.6f})")
