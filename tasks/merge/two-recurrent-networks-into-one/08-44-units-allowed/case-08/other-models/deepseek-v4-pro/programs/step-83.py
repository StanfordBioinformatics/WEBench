# WHY: Compare fixed-point h* with actual mean of h from recorded data to see if they are similar.
import numpy as np

# Compute fixed point for A and B
def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def find_fixed_point(W_ih, W_hh, b_ih, b_hh):
    H = 64
    W_ir = W_ih[:H]; W_iz = W_ih[H:2*H]; W_in = W_ih[2*H:]
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]; b_iz = b_ih[H:2*H]; b_in = b_ih[2*H:]
    b_hr = b_hh[:H]; b_hz = b_hh[H:2*H]; b_hn = b_hh[2*H:]
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    return h

src = np.load('/work/_public.npz')
h_A_fp = find_fixed_point(src['A_W_ih'], src['A_W_hh'], src['A_b_ih'], src['A_b_hh'])
h_B_fp = find_fixed_point(src['B_W_ih'], src['B_W_hh'], src['B_b_ih'], src['B_b_hh'])

# Load recorded state mean from pass1 (8 sequences)
pass1 = np.load('/work/pass_1.npz')
A_state = pass1['A__state']
B_state = pass1['B__state']
A_mean_data = np.mean(A_state, axis=(0,1))
B_mean_data = np.mean(B_state, axis=(0,1))

print("A fixed point vs data mean:")
for j in range(64):
    if abs(h_A_fp[j]) > 0.01 or abs(A_mean_data[j]) > 0.01:
        print(f"  unit {j}: fp={h_A_fp[j]:.6f}, data_mean={A_mean_data[j]:.6f}")

print("\nB fixed point vs data mean:")
for j in range(64):
    if abs(h_B_fp[j]) > 0.01 or abs(B_mean_data[j]) > 0.01:
        print(f"  unit {j}: fp={h_B_fp[j]:.6f}, data_mean={B_mean_data[j]:.6f}")

# Correlation
print("\nCorrelation between fp and data mean A:", np.corrcoef(h_A_fp, A_mean_data)[0,1])
print("Correlation between fp and data mean B:", np.corrcoef(h_B_fp, B_mean_data)[0,1])
