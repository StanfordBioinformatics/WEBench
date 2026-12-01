# WHY: Design a proper deblur filter g (length 11) that inverts h (Wiener deconvolution with impulse target),
# then absorb the linear approximation of the inverse camera into conv1.
import numpy as np
from scipy.signal import convolve2d, convolve
from scipy.ndimage import convolve1d
from scipy.linalg import toeplitz, solve

# Load weights from preloaded W
conv1_w = W['conv1_w'].copy()  # (32,3,3,5)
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

cam_mix = W['cam_mix']  # (3,3)
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']  # (3,)
cam_blur = W['cam_blur']  # (11,)

h = cam_blur.astype(np.float64)
h = h / h.sum()

# 1. Compute inverse color matrix M = A_inv @ diag(1/gamma)
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
D = np.diag(1.0 / cam_gamma)
M = A_inv @ D  # (3,3)
print("M (A_inv @ diag(1/gamma)):\n", M)

# 2. Design deblur filter g (length 11) such that g * h ≈ delta.
# Build convolution matrix H: for h of length 11, g of length 11, full convolution length 21.
# H is (21, 11). We want H @ g = d, where d is length 21 with 1 at center (index 10).
L = len(h)
H = np.zeros((2*L-1, L))
for i in range(L):
    H[i:i+L, i] = h
# H is Toeplitz. d:
d = np.zeros(2*L-1)
d[L-1] = 1.0  # center index = 10 (0-indexed)

# Solve least squares with regularization to keep filter smooth
lambda_reg = 0.1  # regularization
# Normal equations: (H^T H + lambda I) g = H^T d
HTH = H.T @ H
reg = lambda_reg * np.eye(L)
# Also add a constraint that sum(g) = 1? We'll solve and then rescale? Or include in least squares.
# Let's solve directly:
g = np.linalg.solve(HTH + reg, H.T @ d)
# Ensure sum is 1: if not, we can rescale, but it might affect the delta approximation.
# Better to add a soft constraint: augment with sum(g) = 1.
# Let's do constrained least squares: minimize ||H g - d||^2 subject to sum(g) = 1.
# We can use Lagrange multipliers. But simpler: solve unconstrained, then check sum.
print("g sum before rescale:", g.sum())
# Rescale so sum=1:
g = g / g.sum()
print("g sum after rescale:", g.sum())

# Check convolution g * h
conv_gh = np.convolve(g, h, mode='full')
center = len(conv_gh)//2
print("(g*h) center:", conv_gh[center])
print("g kernel:", g)

# 3. Build 2D separable deblur filter G2 = outer(g, g)
G2 = np.outer(g, g)  # (11,11)

# 4. Modify conv1_w: new_conv1_w_{j,c} = sum_d M_{c,d} * (G2 * conv1_w_{j,d})
# where * is full convolution, then take central 3x5.
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for c in range(3):  # output channel c corresponds to original input channel c? Wait.
        # source conv1_w has shape (out_ch, in_ch, kh, kw). in_ch is 3 (RGB).
        # We want to apply color matrix M to the input channels: new input channels are linear combinations of original input channels after deblur.
        # So for each output channel j, new kernel for input channel d is:
        # sum_{c} M[c,d] * (G2 * source_conv1_w_{j,c})
        # Let's clarify: new_conv1 operates on x' (standardized camera image). We want:
        # output_j = sum_d (new_conv1_w_{j,d} * x'_d)
        # approximately = sum_c (source_conv1_w_{j,c} * x_p_c)
        # with x_p = M @ (g * x')  (since x_p_c = sum_d M_{c,d} (g * x'_d) )
        # So output_j = sum_c source_conv1_w_{j,c} * ( sum_d M_{c,d} (g * x'_d) )
        # = sum_d ( sum_c M_{c,d} (source_conv1_w_{j,c} * g) ) * x'_d
        # (since convolution commutes with sum and linearity)
        # Therefore, new_conv1_w_{j,d} = sum_c M_{c,d} (g * source_conv1_w_{j,c})
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]  # note: M is (3,3), M[c,d] is element
        # Convolve temp with G2 (full), then take central 3x5
        full_conv = convolve2d(temp, G2, mode='full')  # (3+11-1, 5+11-1) = (13,15)
        central = full_conv[5:8, 5:10]  # central 3x5
        new_conv1_w[j, d] = central

# Bias: since T(0)=0, no shift. But the linear approximation might introduce a bias if the constant offset is not zero? Actually, our T maps x' to x_p with no constant term because we linearized around 0 and forced the function through 0. However, the true inverse camera might have a non-zero output for x'=0. Let's check: x'=0 corresponds to y=0.5. Inverse gamma: v = 0.5*(2*0.5)^gamma? Wait, inverse: v = 0.5*(2y)^(1/gamma). For y=0.5, v=0.5. Then u=v=0.5. b = 0.5 + A_inv (0.5-0.5)=0.5. p = deblur(b)=0.5. So x_p=4*0.5-2=0. So indeed (0,0) maps to (0,0) under the exact inverse as well. So the constant offset is zero. So bias unchanged.
new_conv1_b = conv1_b.copy()

print("New conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())

# Save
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
np.savez('/work/answer.npz', **answer)
print("Saved answer.npz")
