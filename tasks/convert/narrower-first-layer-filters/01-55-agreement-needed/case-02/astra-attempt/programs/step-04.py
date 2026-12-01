# WHY: Write the 3x3 first layer by constrained, smoothness-weighted projection
# of the supplied kernels, followed by DC-preserving kernel-norm restoration.
# Every calculation concerns weights or a fixed analytic metric; no network is run.
import numpy as np

W = np.load("/work/source_weights.npz")
source = np.asarray(W["conv1_w"],dtype=np.float64)
w = source.reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep = np.flatnonzero(np.abs(coords[:,1]) <= 1)

# Fixed spatial metric: natural-image-inspired low-frequency weighting.
N = 512
freq = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")
r2 = fx*fx+fy*fy
spectrum = (r2+(2*np.pi/128)**2)**(-1.2)*np.exp(-0.35**2*r2)
cov = np.fft.ifft2(spectrum).real
cov /= cov[0,0]
delta = coords[:,None,:]-coords[None,:,:]
C = cov[delta[:,:,0] % N,delta[:,:,1] % N]
Ct = C[np.ix_(keep,keep)]
cross = C[:,keep]

# Projection onto the central 3x3 support, constrained to preserve RGB sums.
P = np.linalg.solve(Ct,cross.T).T
m = np.linalg.solve(Ct,np.ones(9))
m /= m.sum()
dc = w.sum(axis=2)
projected = w @ P
projected += (dc-projected.sum(axis=2))[:,:,None]*m
dc_part = dc[:,:,None]*m
zero_sum = projected-dc_part

# RGB metric: a shared component plus independent colour components.
R = 0.9*np.ones((3,3))+0.1*np.eye(3)
def energy(a, metric):
    return np.einsum("oci,cd,ij,odj->o",a,R,metric,a)

qs = energy(w,C)
qd = energy(dc_part,Ct)
qr = energy(zero_sum,Ct)
gain = np.sqrt(np.maximum(qs-qd,qr)/np.maximum(qr,1e-15))
target = dc_part+gain[:,None,None]*zero_sum

# Remove numerical round-off in the sum constraints.
target += (dc-target.sum(axis=2))[:,:,None]/9
target = np.ascontiguousarray(target.reshape(32,3,3,3),dtype=np.float64)
bias = np.array(W["conv1_b"],dtype=np.float64,copy=True)

assert target.shape == (32,3,3,3)
assert bias.shape == (32,)
assert np.isfinite(target).all() and np.isfinite(bias).all()
assert np.max(np.abs(target)) <= 1e6 and np.max(np.abs(bias)) <= 1e6
assert np.max(np.abs(target.sum(axis=(2,3))-source.sum(axis=(2,3)))) < 1e-12
assert np.array_equal(bias,W["conv1_b"])
np.savez("/work/answer.npz",conv1_w=target,conv1_b=bias)

# Weight-only comparisons, not behavioral tests.
crop = source[:,:,:,1:4].reshape(32,3,9).copy()
fold = source[:,:,:,1:4].copy()
fold[:,:,:,0] += source[:,:,:,0]
fold[:,:,:,-1] += source[:,:,:,-1]
candidates = {"central_crop":crop, "outer_column_fold":fold.reshape(32,3,9),
              "constrained_projection":projected, "submitted":target.reshape(32,3,9)}
for name,t in candidates.items():
    embedded = np.zeros_like(w)
    embedded[:,:,keep] = t
    error = energy(w-embedded,C)
    print(name, "aggregate relative weighted kernel error:",
          float(np.sqrt(error.sum()/qs.sum())))
print("Norm-restoration gains:",np.round(gain,4))
print("Submitted/source weighted norm ratios:",
      np.round(np.sqrt(energy(target.reshape(32,3,9),Ct)/qs),4))
print("Largest RGB-sum discrepancy:",
      np.max(np.abs(target.sum(axis=(2,3))-source.sum(axis=(2,3)))))
print("Bias unchanged:",np.array_equal(bias,W["conv1_b"]))
print("Saved /work/answer.npz; max absolute weight:",np.abs(target).max())

with open("/work/design.txt","w") as f:
    f.write("Weight-only 3x5-to-3x3 constrained projection.\n"
            "Spatial metric: (omega_x^2+omega_y^2+(2*pi/128)^2)^(-1.2)"
            "*exp(-0.35^2*(omega_x^2+omega_y^2)), sampled on a 512x512 grid.\n"
            "Preserve each filter's RGB sums. Restore lost metric norm by scaling"
            " only the zero-sum component. RGB metric = 0.9*ones + 0.1*identity.\n"
            "Bias copied exactly. No network execution or behavioral fitting.\n")
