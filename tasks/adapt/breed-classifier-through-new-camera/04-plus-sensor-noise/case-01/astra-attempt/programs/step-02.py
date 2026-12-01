# WHY: Analyze weight tensors and scalar camera equations only; no images, activations, or network outputs are computed.
import numpy as np
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"])
g = np.asarray(W["cam_gamma"])
r = A.sum(axis=1)
print("linear color map", A)
print("inverse color map", np.linalg.inv(A))
print("color-map singular values", np.linalg.svd(A, compute_uv=False))
print("attainable noiseless sensor ranges", np.column_stack(((1-r)/2, (1+r)/2)))
print("blur second moment", np.sum(W["cam_blur"] * np.arange(-5,6)**2))
K = np.asarray(W["conv1_w"])
s = K.sum(axis=(2,3))
print("first-layer channel sums (R,G,B), filter norm, bias")
for i in range(32):
    print(i, np.round(s[i],4), round(np.linalg.norm(K[i]),4), float(W["conv1_b"][i]))
print("color Gram", np.einsum("ochw,odhw->cd",K,K))
# Exact minimax affine approximation to the convex inverse response on a stated sensor interval.
for coverage in [0.6,0.75,0.85,1.0]:
    rr = coverage*r
    lo,hi = (1-rr)/2, (1+rr)/2
    yl,yh = 0.5*(2*lo)**g, 0.5*(2*hi)**g
    slope = (hi-lo)/(yh-yl)
    # Inverse derivative equals the secant slope at the maximum chord gap.
    uc = 0.5*(g*slope)**(1/(1-g))
    yc = 0.5*(2*uc)**g
    intercept_chord = lo-slope*yl
    gap = slope*yc+intercept_chord-uc
    intercept = intercept_chord-gap/2
    # z=(u-.5)/.25 approximated by slope * t + beta, t=(y-.5)/.25.
    beta = 4*(0.5*slope+intercept-0.5)
    print("coverage",coverage,"inverse slopes",slope,"standardized offsets",beta,
          "sensor minimax error",gap/2)
