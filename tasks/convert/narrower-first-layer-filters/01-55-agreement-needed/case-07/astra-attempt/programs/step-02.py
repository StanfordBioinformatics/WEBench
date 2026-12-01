# WHY: Compute weight-only kernel projections under stated analytic spectral priors,
# including the known padding geometry; inspect approximation errors and energy loss.
import numpy as np
from scipy.linalg import solve

src = np.load("/work/source_weights.npz")
w = src["conv1_w"].reshape(32,3,15)
coords = np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
keep = np.flatnonzero(np.abs(coords[:,1]) <= 1)
N = 512
freq = 2*np.pi*np.fft.fftfreq(N)
fy, fx = np.meshgrid(freq, freq, indexing="ij")
r2 = fx*fx + fy*fy
footprint = np.sinc(fx/(2*np.pi))**2 * np.sinc(fy/(2*np.pi))**2
dy = coords[:,None,0] - coords[None,:,0]
dx = coords[:,None,1] - coords[None,:,1]

centres = np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
positions = centres[:,None,:] + coords[None,:,:]
valid = np.all((positions >= 0) & (positions < 64), axis=2).astype(float)
mask = valid.T @ valid / len(centres)

def covariance(exponent):
    spectrum = (r2 + (2*np.pi/64)**2)**(-exponent/2) * footprint
    corr = np.fft.ifft2(spectrum).real
    corr /= corr[0,0]
    c = corr[dy % N, dx % N]
    print("exponent", exponent, "corr along row", np.round(corr[0,:6],4))
    return c, c*mask

def projection(c):
    ct = c[np.ix_(keep,keep)]
    p = solve(ct, c[keep], assume_a="pos")
    q = solve(ct, np.ones(9), assume_a="pos")
    q /= q.sum()
    p += q[:,None] * (1-p.sum(axis=0))[None,:]
    return p, q, ct

cl0, cl = covariance(2.2)
cc0, cc = covariance(2.6)
pl, ql, tl = projection(cl)
pc, qc, tc = projection(cc)
u = np.ones(3)/np.sqrt(3)
wl = np.einsum("ocp,c->op", w, u)
wc = w - wl[:,None,:]*u[None,:,None]
vl = wl @ pl.T
vc = wc @ pc.T
v = vl[:,None,:]*u[None,:,None]+vc

# Equal marginal channel variance, RGB correlation 0.8:
lam_l, lam_c = 2.6, 0.2
def energy(l, c, kl, kc):
    return (lam_l*np.einsum("op,pq,oq->o",l,kl,l)
            + lam_c*np.einsum("ocp,pq,ocq->o",c,kc,c))
e_source = energy(wl,wc,cl,cc)
e_projected = energy(vl,vc,tl,tc)
dl = wl.sum(axis=1)[:,None]*ql[None,:]
dc = wc.sum(axis=2)[:,:,None]*qc[None,None,:]
e_dc = energy(dl,dc,tl,tc)
rl, rc = vl-dl, vc-dc
e_res = energy(rl,rc,tl,tc)
gain = np.sqrt(np.maximum(e_source-e_dc,0)/np.maximum(e_res,1e-15))
vl_norm = dl + gain[:,None]*rl
vc_norm = dc + gain[:,None,None]*rc
v_norm = vl_norm[:,None,:]*u[None,:,None] + vc_norm

def diagnostics(candidate):
    padded = np.zeros_like(w)
    padded[:,:,keep] = candidate
    err = padded-w
    el = np.einsum("ocp,c->op",err,u)
    ec = err-el[:,None,:]*u[None,:,None]
    return energy(el,ec,cl,cc)/e_source

crop = w[:,:,keep]
fold = crop.copy()
fold[:,:,0::3] += w[:,:,[0,5,10]]
fold[:,:,2::3] += w[:,:,[4,9,14]]
err_projected = diagnostics(v)
err_normalized = diagnostics(v_norm)
err_crop = diagnostics(crop)
err_fold = diagnostics(fold)
print("luminance left-middle outer pixel projection:")
print(np.round(pl[:,5].reshape(3,3),4))
print("chroma left-middle outer pixel projection:")
print(np.round(pc[:,5].reshape(3,3),4))
print("minimum-energy DC spatial templates")
print(np.round(ql.reshape(3,3),4))
print(np.round(qc.reshape(3,3),4))
print("filter: source energy, retained fraction, gain, relative errors [crop, fold, projection, norm-restored]")
for i in range(32):
    print(i, np.round([e_source[i], e_projected[i]/e_source[i], gain[i],
                      err_crop[i],err_fold[i],err_projected[i],err_normalized[i]],4))
print("mean relative weight errors", np.mean(np.stack([err_crop,err_fold,err_projected,err_normalized]),axis=1))
print("maximum source-to-target DC discrepancy", np.max(np.abs(v_norm.sum(axis=2)-w.sum(axis=2))))
print("normalized weights range", v_norm.min(), v_norm.max())
np.savez("/work/projection_analysis.npz", coords=coords, keep=keep, cl=cl, cc=cc,
         pl=pl,pc=pc,ql=ql,qc=qc,tl=tl,tc=tc,
         projected=v.reshape(32,3,3,3), normalized=v_norm.reshape(32,3,3,3),
         gain=gain, e_source=e_source, e_projected=e_projected, e_dc=e_dc,
         errors=np.stack([err_crop,err_fold,err_projected,err_normalized]))
