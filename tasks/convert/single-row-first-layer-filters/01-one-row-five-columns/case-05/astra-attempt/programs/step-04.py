# WHY: Construct a row-only kernel closest in a fixed smoothness metric while preserving colour DC and kernel energy.
import numpy as np

z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
b = z["conv1_b"]
xy = np.array([(y,x) for y in (-1,0,1) for x in range(-2,3)])
idx = np.arange(5,10)
N = 256
freq = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")

# Fixed natural-image smoothness prior: approximately inverse-power spectrum,
# finite image scale, and mild pixel-scale smoothing. No image samples are used.
alpha = 2.4
psd = (fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
psd *= np.exp(-0.35**2*(fx*fx+fy*fy))
ac = np.fft.ifft2(psd).real
ac /= ac[0,0]
delta = xy[:,None,:]-xy[None,:,:]
R = ac[delta[:,:,0]%N,delta[:,:,1]%N]
R0 = R[np.ix_(idx,idx)]
Q = 0.9*np.ones((3,3)) + 0.1*np.eye(3)

def energy(A,R):
    return np.einsum("oci,cd,ij,odj->o",A,Q,R,A)

# Minimum-energy row kernel carrying the required colour DC coefficients.
u = np.linalg.solve(R0,np.ones(5))
u /= u.sum()
dc = w.sum(2)
base = dc[:,:,None]*u[None,None,:]

# DC-constrained orthogonal projection into the middle-row subspace.
P = np.linalg.solve(R0,R[idx,:]).T
P += (1-P.sum(1))[:,None]*u[None,:]
projected = w@P
detail = projected-base

es = energy(w,R)
eb = energy(base,R0)
ed = energy(detail,R0)
scale = np.sqrt(np.maximum(es-eb,0)/np.maximum(ed,1e-20))
v = base + scale[:,None,None]*detail
ev = energy(v,R0)

embedded = np.zeros_like(w)
embedded[:,:,idx] = v
cross = np.einsum("oci,cd,ij,odj->o",w,Q,R,embedded)
overlap = cross/np.sqrt(es*ev)

print("Minimum-energy DC basis:",np.round(u,5))
print("o | detail scale | source energy | base energy | final/source norm | overlap")
for o in range(32):
    print(o,np.round([scale[o],es[o],eb[o],np.sqrt(ev[o]/es[o]),overlap[o]],4))
print("Maximum DC discrepancy:",np.max(np.abs(v.sum(2)-dc)))
print("Weight range:",v.min(),v.max())
np.savez("/work/projected_normalized.npz",conv1_w=v[:,:,None,:],conv1_b=b)
np.savez("/work/design_stats.npz",R=R,R0=R0,Q=Q,P=P,base=base,
         projected=projected,scale=scale,source_energy=es,base_energy=eb,
         detail_energy=ed,final_energy=ev,overlap=overlap)
