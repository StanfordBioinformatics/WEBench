# WHY: Examine weight-only filter geometry and analytic kernel-projection errors;
# no images, network evaluations, or activation targets are constructed.
import numpy as np
S = np.load("/work/source_weights.npz")
w = S["conv1_w"]
b = S["conv1_b"]
for i in range(32):
    print(f"\nfilter {i}, bias {b[i]:+.3f}, conv2 channel norm "
          f"{np.linalg.norm(S['conv2_w'][:,i]):.3f}")
    print(np.array2string(w[i].sum(axis=0), precision=3, suppress_small=True))

# A deterministic frequency metric: radial power proportional to
# (omega^2 + (2*pi/64)^2)^(-alpha/2), representing smooth natural-image structure.
N = 512
f = 2*np.pi*np.fft.fftfreq(N)
fy, fx = np.meshgrid(f, f, indexing="ij")
coords = np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
keep = np.array([i for i,(y,x) in enumerate(coords) if abs(x)<=1])
W15 = w.reshape(32,3,15)
print("\nKernel metric diagnostics:")
for alpha in (1.5,2.,2.5,3.):
    power = (fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
    cov = np.fft.ifft2(power).real
    cov /= cov[0,0]
    delta = coords[:,None,:]-coords[None,:,:]
    C = cov[delta[:,:,0] % N, delta[:,:,1] % N]
    T = np.linalg.solve(C[np.ix_(keep,keep)], C[keep,:]).T
    V = W15 @ T
    err = W15.copy()
    err[:,:,keep] -= V
    # The RGB metric gives correlated channels, without using any input examples.
    R = np.full((3,3), .9) + .1*np.eye(3)
    energy = np.einsum("oci,ij,odj,cd->o", W15,C,W15,R)
    loss = np.einsum("oci,ij,odj,cd->o", err,C,err,R)
    ratio = loss/energy
    gain = np.sqrt(1/(1-ratio))
    print("alpha",alpha,"outer top-left projection:\n",T[0].reshape(3,3))
    print("relative errors:",np.round(ratio,3))
    print("norm-matching factors:",np.round(gain,3))
    print("projection DC sums:",np.round(T.sum(axis=1),4))
