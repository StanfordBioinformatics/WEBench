# WHY: Create a first candidate GRU that approximates the source by copying weights with scaling
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n_src = 52
H = 51  # GRU hidden units

# We'll use source units 0..50 (51 units), dropping unit 51 (or some other)
# Actually we need 51 units. Let's take the first 51 source units.
# But we need to map source state to GRU state. Let's just use source units 0..50.

# Choose a scaling factor. Let's try a small scale to keep tanh linear.
# Based on observed max values (up to ~350), scale = 1e-4 would make max ~0.035.
scale = 1e-4

# We'll set:
# r_i = sigmoid(L * pre_i) -> 1 if pre_i > 0, 0 if pre_i < 0.
# But for simplicity, first try: r_i = 1 always, z_i = 0 always.
# Then h_i = tanh(scale * pre_i). This will be a smooth version of pre_i, no ReLU.
# Let's see if this works at all.

L = 1000.0  # large gain for sigmoids

# Initialize GRU weight arrays
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V_gr = np.zeros((4, H))
c_gr = np.zeros(4)

# For each source unit i (0..50), map to GRU unit i
for i in range(H):
    # Reset gate r_i: we want r_i = sigmoid( L * scale * pre_i )
    # pre_i = W_i h + U_i x + b_i
    # r_i uses: W_ir x + b_ir + W_hr h + b_hr
    # Set: W_ir[i] = L * scale * U_i, b_ir[i] = L * scale * b_i, W_hr[i] = L * scale * W_i, b_hr[i] = 0
    W_ih[i, :] = L * scale * source_U[i, :]
    b_ih[i] = L * scale * source_b[i]
    W_hh[i, :H] = L * scale * source_W[i, :H]  # only to other used units
    b_hh[i] = 0.0

    # Update gate z_i: we want z_i = sigmoid( -L * scale * pre_i ) -> 0 if pre_i>0, 1 if pre_i<0
    # Set: W_iz = -L * scale * U_i, b_iz = -L * scale * b_i, W_hz = -L * scale * W_i, b_hz = 0
    W_ih[H + i, :] = -L * scale * source_U[i, :]
    b_ih[H + i] = -L * scale * source_b[i]
    W_hh[H + i, :H] = -L * scale * source_W[i, :H]
    b_hh[H + i] = 0.0

    # Candidate n_i: we want n_i = tanh( scale * pre_i )
    # n_i = tanh( W_in x + b_in + r_i * (W_hn h + b_hn) )
    # We'll put the input part in W_in, and recurrent part in W_hn (gated by r_i).
    # When r_i=1: n_i = tanh( scale*U_i x + scale*b_i + scale*W_i h ) = tanh(scale*pre_i)
    # When r_i=0: n_i = tanh( scale*U_i x + scale*b_i ) — this is not 0! But if pre_i < 0, we want h_i=0.
    # However, with z_i=1 when pre_i<0, h_i = h_{t-1}, not 0. So this doesn't reset to 0.
    # Let's try a different strategy: set z_i = 0 always, and use r_i to gate. 
    # To make h_i=0 when pre_i<0, we set r_i=0 and also set W_in and b_in such that the input part is 0? 
    # We can't easily. For now, just approximate.
    W_ih[2*H + i, :] = scale * source_U[i, :]
    b_ih[2*H + i] = scale * source_b[i]
    W_hh[2*H + i, :H] = scale * source_W[i, :H]
    b_hh[2*H + i] = 0.0

# Output layer: y = V_src h_src + c_src. We have h_GRU ≈ scale * h_src (for first 51 units).
# So V_GRU = V_src / scale for the first 51 columns. We drop the 52nd source unit.
V_gr[:, :H] = source_V[:, :H] / scale
c_gr[:] = source_c

# Save candidate
np.savez('/work/candidate1.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_gr, c=c_gr)
print("Candidate 1 saved")
print("W_ih shape:", W_ih.shape)
print("W_hh shape:", W_hh.shape)
print("Max abs W_ih:", np.max(np.abs(W_ih)))
print("Max abs W_hh:", np.max(np.abs(W_hh)))
print("Max abs V:", np.max(np.abs(V_gr)))
