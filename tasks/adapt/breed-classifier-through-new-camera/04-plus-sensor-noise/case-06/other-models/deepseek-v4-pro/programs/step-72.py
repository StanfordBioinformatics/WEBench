# WHY: Generate several candidate networks with different Wiener filter regularization lambdas,
# using M from pointwise regression (candidate10) and g from Wiener filter with variable lambda.
import numpy as np
from scipy.signal import convolve2d

# Load source weights
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
conv2_w = W['conv2_w'].copy()
conv2_b = W['conv2_b'].copy()
conv3_w = W['conv3_w'].copy()
conv3_b = W['conv3_b'].copy()
conv4_w = W['conv4_w'].copy()
conv4_b = W['conv4_b'].copy()
conv5_w = W['conv5_w'].copy()
conv5_b = W['conv5_b'].copy()
conv6_w = W['conv6_w'].copy()
conv6_b = W['conv6_b'].copy()
attn_q = W['attn_q'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()
fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

# M from pointwise regression on noisy samples (candidate10)
M_reg = np.array([[ 7.32224372, -0.28425189, -0.7721928 ],
                  [-0.74413268,  4.18972162, -0.50996863],
                  [ 0.07844695, -0.54434933,  5.16069809]])
c_reg = np.array([-2.63233101, -0.96305484, -1.84465725])

# For each lambda, design Wiener filter g
L = len(h)
N_ft = 64
H_ft = np.fft.rfft(h, n=N_ft)

lambdas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

for lam in lambdas:
    G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + lam)
    g_full = np.fft.irfft(G_ft, n=N_ft)
    mid = N_ft // 2
    g = g_full[mid-5:mid+6]
    g = g / g.sum()  # normalize sum to 1
    
    # Compute bias B for standardized space
    g_sum = g.sum()
    B = 2 * g_sum * (M_reg @ np.ones(3)) + 4 * c_reg - 2
    
    # Absorb into conv1
    G2 = np.outer(g, g)
    new_conv1_w = np.zeros_like(conv1_w)
    for j in range(32):
        for d in range(3):
            temp = np.zeros((3,5), dtype=np.float64)
            for c in range(3):
                temp += M_reg[c, d] * conv1_w[j, c]
            full_conv = convolve2d(temp, G2, mode='full')
            new_conv1_w[j, d] = full_conv[5:8, 5:10]
    
    new_conv1_b = conv1_b.copy()
    for j in range(32):
        extra = 0.0
        for c in range(3):
            extra += B[c] * np.sum(conv1_w[j, c])
        new_conv1_b[j] += extra
    
    # Check magnitude
    if np.any(np.abs(new_conv1_w) > 1e6) or np.any(np.abs(new_conv1_b) > 1e6):
        print(f"lambda {lam}: weights too large, skipping")
        continue
    
    answer = {
        'conv1_w': new_conv1_w,
        'conv1_b': new_conv1_b,
        'conv2_w': conv2_w,
        'conv2_b': conv2_b,
        'conv3_w': conv3_w,
        'conv3_b': conv3_b,
        'conv4_w': conv4_w,
        'conv4_b': conv4_b,
        'conv5_w': conv5_w,
        'conv5_b': conv5_b,
        'conv6_w': conv6_w,
        'conv6_b': conv6_b,
        'attn_q': attn_q,
        'fc1_w': fc1_w,
        'fc1_b': fc1_b,
        'fc2_w': fc2_w,
        'fc2_b': fc2_b,
    }
    np.savez(f'/work/cand_lam_{lam}.npz', **answer)
    print(f"Saved cand_lam_{lam}.npz, g sum={g_sum:.4f}, B={B}")

print("Done generating candidates.")
