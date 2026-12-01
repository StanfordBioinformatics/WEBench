# WHY: Write the final first layer using a DC-constrained, spectral-energy-
# preserving support projection. All calculations use weights and analytic priors.
import numpy as np
from scipy.linalg import solve

s = np.load("/work/source_weights.npz")
w = s["conv1_w"].reshape(32,3,15)
b = np.array(s["conv1_b"], dtype=np.float64, copy=True)

coords = np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
keep = np.flatnonzero(np.abs(coords[:,1]) <= 1)
N = 512
omega = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(omega,omega,indexing="ij")
r2 = fx*fx+fy*fy
foot = np.sinc(fx/(2*np.pi))**2 * np.sinc(fy/(2*np.pi))**2
dy = coords[:,None,0]-coords[None,:,0]
dx = coords[:,None,1]-coords[None,:,1]

centres = np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
positions = centres[:,None,:]+coords[None,:,:]
valid = np.all((positions >= 0) & (positions < 64),axis=2).astype(np.float64)
boundary = valid.T @ valid / len(centres)

def spatial_cov(exponent):
    ps = (r2+(2*np.pi/64)**2)**(-exponent/2)*foot
    c = np.fft.ifft2(ps).real
    c /= c[0,0]
    return c[dy%N,dx%N]*boundary

# Fixed broad priors, not fitted to examples or network behavior.
cl = 0.5*spatial_cov(2.2)+0.5*spatial_cov(3.0)
cc = 0.5*spatial_cov(2.6)+0.5*spatial_cov(3.4)
rho = 0.85
lam_l,lam_c = 1+2*rho,1-rho

def support_projection(c):
    ct = c[np.ix_(keep,keep)]
    p = solve(ct,c[keep],assume_a="pos")
    q = solve(ct,np.ones(9),assume_a="pos")
    q /= q.sum()
    p += q[:,None]*(1-p.sum(axis=0))[None,:]
    return p,q,ct

pl,ql,tl = support_projection(cl)
pc,qc,tc = support_projection(cc)
u = np.ones(3)/np.sqrt(3)
wl = np.einsum("ocp,c->op",w,u)
wc = w-wl[:,None,:]*u[None,:,None]
vl = wl @ pl.T
vc = wc @ pc.T

def energy(l,c,kl,kc):
    return (lam_l*np.einsum("op,pq,oq->o",l,kl,l)
            +lam_c*np.einsum("ocp,pq,ocq->o",c,kc,c))

# Minimum-energy component with the required per-channel DC gains.
dl = wl.sum(axis=1)[:,None]*ql[None,:]
dc = wc.sum(axis=2)[:,:,None]*qc[None,None,:]
rl,rc = vl-dl,vc-dc
e_source = energy(wl,wc,cl,cc)
e_dc = energy(dl,dc,tl,tc)
e_res = energy(rl,rc,tl,tc)
assert np.all(e_source > e_dc)
assert np.all(e_res > 0)

# Radial scaling in the zero-DC subspace restores the source spectral norm.
gain = np.sqrt((e_source-e_dc)/e_res)
out_l = dl+gain[:,None]*rl
out_c = dc+gain[:,None,None]*rc
out = out_l[:,None,:]*u[None,:,None]+out_c
out = np.ascontiguousarray(out.reshape(32,3,3,3),dtype=np.float64)

assert out.shape == (32,3,3,3)
assert b.shape == (32,)
assert np.isfinite(out).all() and np.isfinite(b).all()
assert max(np.abs(out).max(),np.abs(b).max()) <= 1e6
assert np.array_equal(b,s["conv1_b"])
np.savez("/work/answer.npz",conv1_w=out,conv1_b=b)

def relative_kernel_error(candidate):
    embedded = np.zeros_like(w)
    embedded[:,:,keep] = candidate.reshape(32,3,9)
    delta = embedded-w
    dlum = np.einsum("ocp,c->op",delta,u)
    dchrom = delta-dlum[:,None,:]*u[None,:,None]
    return energy(dlum,dchrom,cl,cc)/e_source

err = relative_kernel_error(out)
err_crop = relative_kernel_error(w[:,:,keep])
e_out = energy(out_l,out_c,tl,tc)
dc_error = np.max(np.abs(out.sum(axis=(2,3))-s["conv1_w"].sum(axis=(2,3))))
print("Saved /work/answer.npz")
print("DC-gain maximum absolute discrepancy:",dc_error)
print("Spectral-energy maximum relative discrepancy:",
      np.max(np.abs(e_out/e_source-1)))
print("Mean relative spectral kernel error, final:",err.mean())
print("Mean relative spectral kernel error, center crop:",err_crop.mean())
print("Zero-DC gain range:",gain.min(),gain.max())
print("Maximum absolute submitted weight:",np.abs(out).max())
print("Biases exactly unchanged:",np.array_equal(b,s["conv1_b"]))
print("No networks were run; no photo agreement was measured.")
np.savez("/work/final_weight_diagnostics.npz",
         gain=gain,relative_kernel_error=err,source_energy=e_source,
         target_energy=e_out,cl=cl,cc=cc)
