# WHY: Analyze blur kernel to estimate sigma, design optimal 1D sharpening filters (length 3 and 5), and compute Laplacian sharpening.
import numpy as np
from scipy.signal import convolve, convolve2d
from scipy.ndimage import convolve1d

h = W['cam_blur'].astype(np.float64)
h = h / h.sum()
L = len(h)  # 11
# Compute sigma from second moment
x = np.arange(L) - (L-1)/2
var = np.sum(h * x**2)
sigma = np.sqrt(var)
print("h sigma:", sigma)

# 1D least squares inverse filter of length K
def design_inverse_1d(h, K):
    L = len(h)
    H = np.zeros((L+K-1, K))
    for i in range(K):
        H[i:i+L, i] = h
    d = np.zeros(L+K-1)
    d[(L+K-1)//2] = 1.0
    # Solve least squares with small regularization for stability
    reg = 0.01 * np.eye(K)
    s = np.linalg.solve(H.T @ H + reg, H.T @ d)
    return s

s3 = design_inverse_1d(h, 3)
s5 = design_inverse_1d(h, 5)
print("s3:", s3)
print("s5:", s5)

# Check their convolution with h
def check_inverse(s):
    conv = np.convolve(s, h, mode='full')
    center = len(conv)//2
    print(f"  center: {conv[center]:.3f}, max: {conv.max():.3f}, side lobe: {np.max(np.abs(np.delete(conv, center))):.3f}")

print("s3 * h:")
check_inverse(s3)
print("s5 * h:")
check_inverse(s5)

# Design Laplacian sharpening with alpha = sigma^2 / 2
alpha = sigma**2 / 2
print("alpha for unsharp masking:", alpha)

# Build 3x5 Laplacian sharpening kernel: identity + alpha * Laplacian
# We'll create a 3x5 kernel with center 1, and Laplacian applied.
# Laplacian kernel 3x3: [[0,1,0],[1,-4,1],[0,1,0]]? Actually, standard Laplacian is [[0,1,0],[1,-4,1],[0,1,0]].
# We can embed it in a 3x5 kernel by placing it in the middle columns.
lap_3x3 = np.array([[0, 1, 0],
                    [1, -4, 1],
                    [0, 1, 0]], dtype=np.float64)
# Embed in 3x5 with zeros
S_lap = np.zeros((3,5))
S_lap[:, 1:4] = lap_3x3  # center columns 1,2,3
# Identity part: center pixel is at (1,2) (0-indexed). We'll add identity after.
# sharpening = identity - alpha * Laplacian? Wait, inverse filter is identity + (sigma^2/2)*Laplacian? 
# Actually, Laplacian is negative of second derivative. The frequency response of Laplacian is -k^2. 
# So to get 1 + (sigma^2/2) k^2, we need identity - (sigma^2/2) * Laplacian.
# Because Laplacian has negative sign? Let's check: for a Gaussian, inverse is exp(sigma^2 k^2 /2) ≈ 1 + (sigma^2/2) k^2.
# Laplacian in spatial domain: if we use kernel [[0,1,0],[1,-4,1],[0,1,0]], its Fourier transform is -k^2 (approximately).
# So -Laplacian gives +k^2. Thus identity + (sigma^2/2) * (-Laplacian) = identity - (sigma^2/2) * Laplacian.
# Let's test: apply Laplacian to a simple signal.
# We'll use identity - alpha * Laplacian.
S_sharp = np.zeros((3,5))
S_sharp[1,2] = 1.0  # identity
S_sharp += -alpha * S_lap
print("S_sharp (3x5):")
print(S_sharp)
# Check sum
print("sum:", S_sharp.sum())

# Also design a separable sharpening filter using s3 (vertical) and s5 (horizontal)
S_sep = np.outer(s3, s5)
print("S_sep shape:", S_sep.shape)
print("S_sep:")
print(S_sep)

# We'll use these to modify conv1.
