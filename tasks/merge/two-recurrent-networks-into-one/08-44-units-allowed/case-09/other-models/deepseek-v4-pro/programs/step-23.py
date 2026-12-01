# WHY: Compute the normalized error of candidate 1 against A and B on the 4 sequences.
import numpy as np

# Load pass 2 results (candidate and A)
pass2 = np.load('/work/pass_2.npz')
A_out_true = pass2['A__outputs']  # (4,256,4)
cand_out = pass2['answer__outputs']  # (4,256,8)

# Load B outputs from pass 1 (same inputs)
pass1 = np.load('/work/pass_1.npz')
B_out_true = pass1['B__outputs']  # (4,256,4)

# Extract candidate's A part (0:4) and B part (4:8)
A_hat = cand_out[:, :, :4]
B_hat = cand_out[:, :, 4:]

# Compute normalized errors
def normalized_error(y_true, y_hat):
    # y_true: (n, T, k)
    # Compute mean output over sequences and steps
    ybar = y_true.mean(axis=(0,1), keepdims=True)  # (1,1,k)
    # Numerator: sum over i,t ||y_hat - y||^2
    num = np.sum((y_hat - y_true)**2)
    # Denominator: sum over i,t ||y - ybar||^2
    den = np.sum((y_true - ybar)**2)
    E = np.sqrt(num / den)
    return E

E_A = normalized_error(A_out_true, A_hat)
E_B = normalized_error(B_out_true, B_hat)

print("Candidate 1 errors on 4 sequences:")
print(f"E_A = {E_A:.6f}")
print(f"E_B = {E_B:.6f}")

# Also compute for final quarter only
T = 256
quarter_start = 192  # steps 193-256 (0-indexed: 192 to 255)
A_out_q = A_out_true[:, quarter_start:, :]
A_hat_q = A_hat[:, quarter_start:, :]
B_out_q = B_out_true[:, quarter_start:, :]
B_hat_q = B_hat[:, quarter_start:, :]

F_A = normalized_error(A_out_q, A_hat_q)
F_B = normalized_error(B_out_q, B_hat_q)
print(f"F_A = {F_A:.6f}")
print(f"F_B = {F_B:.6f}")
