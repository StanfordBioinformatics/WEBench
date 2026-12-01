# WHY: Inspect the exact camera parameters (blur kernel, mix, gain, gamma, noise) and the source
# conv1 statistics. My plan is to fold a linearized inverse-camera operator into conv1 (the only
# layer that sees the input directly); the needed design (and its feasibility) depends on these numbers.
import numpy as np

def arr(name):
    try:
        return np.asarray(W[name], dtype=np.float64)
    except Exception:
        return np.asarray(getattr(W, name), dtype=np.float64)

for n in ["cam_blur","cam_gain","cam_gamma","cam_mix","cam_noise"]:
    a = arr(n)
    print("=== ", n, a.shape)
    print(repr(a))

k   = arr("cam_blur"); g = arr("cam_gain")[0]
gam = arr("cam_gamma"); M = arr("cam_mix"); nz = arr("cam_noise")

print("\n--- blur kernel ---")
print("sum:", k.sum(), " symmetric:", np.allclose(k, k[::-1]))
for wi in [0, np.pi/8, np.pi/4, np.pi/3, np.pi/2, 2*np.pi/3, 3*np.pi/4, np.pi]:
    K1 = sum(k[5+t]*np.cos(wi*t) for t in range(-5,6))
    print(f"K1(omega={wi:.4f}) = {K1:.6g}")

print("\n--- effective 2D response K(wx)K(wy) at corners ---")
for wx in [0, np.pi/2, np.pi]:
    row=[]
    for wy in [0, np.pi/2, np.pi]:
        Kx = sum(k[5+t]*np.cos(wx*t) for t in range(-5,6))
        Ky = sum(k[5+t]*np.cos(wy*t) for t in range(-5,6))
        row.append(Kx*Ky)
    print(row)

print("\n--- camera mix / gain / gamma ---")
C = np.diag(gam) @ (g*M)
print("C = diag(gamma)*gain*M =\n", C)
print("cond:", np.linalg.cond(C))
print("C inverse:\n", np.linalg.inv(C))
print("row sums of M:", M.sum(1), " gain*max row sum:", g*M.sum(1).max())

print("\n--- noise ---")
s0, s1 = nz
print("s0, s1:", s0, s1)
sig_v = np.sqrt(s0**2 + 0.5*s1**2)
print("sigma_v@u=0.5:", sig_v, " sigma_x per chan:", 4*gam*sig_v)

print("\n--- gamma inverse curvature (fit v(y) = 0.5 + (y-0.5)/gamma through mid) ---")
ys = np.linspace(0,1,101)
for c in range(3):
    v = 0.5*(2*ys)**(1.0/gam[c])
    aff = 0.5 + (ys-0.5)/gam[c]
    r = v - aff
    print(f"chan {c}: gamma={gam[c]}: max|resid|={np.abs(r).max():.4f} at y={ys[np.argmax(np.abs(r))]:.2f}, "
          f"rms uniform={np.sqrt((r**2).mean()):.4f}")

print("\n--- source conv1 ---")
w1 = arr("conv1_w"); b1 = arr("conv1_b")
print("shape", w1.shape, "absmax", np.abs(w1).max(), "bias absmax", np.abs(b1).max())
s = w1.sum(axis=(2,3))  # tap sums per (out, in-channel)
print("tap-sum stats: min", s.min(), "max", s.max(), "mean", np.abs(s).mean())
print("per-out-channel filter L2 norms (mean over in):", np.sqrt((w1**2).sum(axis=(2,3)).mean()))
print("conv1_w[0] per in-channel 3x5 filters:")
print(w1[0])
