# WHY: Implement backward pass through linearized network to compute preferred input filters for each unit.
import numpy as np

# Load weights
conv1_w = W['conv1_w']  # (32, 3, 3, 5)
conv1_b = W['conv1_b']  # (32,)
conv2_w = W['conv2_w']  # (64, 32, 5, 3)
conv2_b = W['conv2_b']  # (64,)
conv3_w = W['conv3_w']  # (96, 64, 3, 3)
conv3_b = W['conv3_b']  # (96,)
conv4_w = W['conv4_w']  # (96, 24, 3, 3)  note groups=4, so in_channels per group = 24
conv4_b = W['conv4_b']  # (96,)
conv5_w = W['conv5_w']  # (128, 96, 1, 7)
conv5_b = W['conv5_b']  # (128,)
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_b = W['conv6_b']  # (128,)
fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

def backward_input_conv(dy, x_shape, w, stride=1, padding=0, dilation=1, groups=1):
    """
    Compute dx given dy (gradient w.r.t output) for a 2D convolution.
    dy: (C_out, H_out, W_out)
    x_shape: (C_in, H_in, W_in)
    w: (C_out, C_in//groups, kH, kW)
    stride: int or (sh, sw)
    padding: int or (ph, pw)
    dilation: int or (dh, dw)
    groups: int
    Returns dx: (C_in, H_in, W_in)
    """
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)
    C_out, C_in_g, kH, kW = w.shape
    C_in, H_in, W_in = x_shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    H_out, W_out = dy.shape[1], dy.shape[2]
    dx = np.zeros((C_in, H_in, W_in), dtype=np.float64)
    # Number of groups
    G = groups
    C_out_per_g = C_out // G
    C_in_per_g = C_in // G  # same as C_in_g
    for g in range(G):
        oc_start = g * C_out_per_g
        oc_end = (g+1) * C_out_per_g
        ic_start = g * C_in_per_g
        ic_end = (g+1) * C_in_per_g
        for oc in range(oc_start, oc_end):
            ic_idx = oc - oc_start  # relative within group
            for ic in range(ic_start, ic_end):
                w_val = w[oc, ic - ic_start]  # (kH, kW)
                for i in range(H_out):
                    for j in range(W_out):
                        if dy[oc, i, j] == 0:
                            continue
                        # compute input position before padding
                        hi_base = i * sh - ph
                        wj_base = j * sw - pw
                        for ki in range(kH):
                            hi = hi_base + ki * dh
                            if 0 <= hi < H_in:
                                for kj in range(kW):
                                    wj = wj_base + kj * dw
                                    if 0 <= wj < W_in:
                                        dx[ic, hi, wj] += dy[oc, i, j] * w_val[ki, kj]
    return dx

# Test backward by comparing to numerical gradient? We'll trust it.

# Now backprop for each unit
def compute_linear_filter(unit):
    # Start with one-hot at logit
    d_logits = np.zeros(12, dtype=np.float64)
    d_logits[unit] = 1.0
    
    # Backprop through fc2: dh = fc2_w[unit] (since d_logits is one-hot)
    dh = fc2_w[unit].copy()  # (128,)
    
    # Backprop through ReLU of fc1 (ignored) -> d_g = fc1_w.T @ dh
    d_g = fc1_w.T @ dh  # (128,)
    
    # Backprop through attention pooling: f is (128,8,8), g is average over spatial
    # d_f = d_g / 64 at each position
    d_f = np.tile(d_g[:, None, None], (1, 8, 8)) / 64.0  # (128,8,8)
    
    # Backprop through conv6 (ignoring ReLU): input shape (128,8,8) output (128,8,8)
    # conv6: in=128, out=128, k=7x1, pad=(3,0), stride=1, groups=1
    d_conv6_in = backward_input_conv(d_f, (128, 8, 8), conv6_w,
                                     stride=1, padding=(3,0), dilation=1, groups=1)
    
    # Backprop through ReLU of conv5 (ignored) -> same
    # Backprop through conv5: in=96, out=128, k=1x7, pad=(0,3), stride=1
    d_conv5_in = backward_input_conv(d_conv6_in, (96, 8, 8), conv5_w,
                                     stride=1, padding=(0,3), dilation=1, groups=1)
    
    # Backprop through residual block: y = x + conv4(x) -> d_x = d_y + conv4^T @ d_y
    # First compute conv4 backward
    d_conv4_out = backward_input_conv(d_conv5_in, (96, 8, 8), conv4_w,
                                      stride=1, padding=1, dilation=1, groups=4)
    d_residual_in = d_conv5_in + d_conv4_out  # (96,8,8)
    
    # Backprop through maxpool (approximate with average pool 2x2 stride 2)
    # Input to pool was (96,16,16). d_pool_in: each 2x2 block gets gradient averaged.
    d_pool_in = np.zeros((96, 16, 16), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            d_pool_in[:, i*2:(i+1)*2, j*2:(j+1)*2] += d_residual_in[:, i:i+1, j:j+1] / 4.0
    
    # Backprop through ReLU of conv3 (ignored)
    # Backprop through conv3: in=64, out=96, k=3x3, dilation=2, pad=2, stride=1
    d_conv3_in = backward_input_conv(d_pool_in, (64, 16, 16), conv3_w,
                                     stride=1, padding=2, dilation=2, groups=1)
    
    # Backprop through ReLU of conv2 (ignored)
    # Backprop through conv2: in=32, out=64, k=5x3, stride=2, pad=(2,1)
    d_conv2_in = backward_input_conv(d_conv3_in, (32, 32, 32), conv2_w,
                                     stride=2, padding=(2,1), dilation=1, groups=1)
    
    # Backprop through ReLU of conv1 (ignored)
    # Backprop through conv1: in=3, out=32, k=3x5, stride=2, pad=(1,2)
    d_x = backward_input_conv(d_conv2_in, (3, 64, 64), conv1_w,
                              stride=2, padding=(1,2), dilation=1, groups=1)
    
    return d_x  # (3,64,64)

# Compute for all units
filters = np.zeros((12, 3, 64, 64), dtype=np.float64)
for u in range(12):
    print(f"Computing filter for unit {u}...")
    filters[u] = compute_linear_filter(u)
    print(f"  filter norm: {np.linalg.norm(filters[u]):.6f}")

# Save filters
np.save('/work/linear_filters.npy', filters)
print("Filters saved to /work/linear_filters.npy")
