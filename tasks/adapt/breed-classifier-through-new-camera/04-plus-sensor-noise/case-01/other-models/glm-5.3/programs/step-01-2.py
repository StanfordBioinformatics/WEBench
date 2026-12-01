# WHY: Build the adapted conv1: FIR Wiener estimate of the source conv1 pre-activations from the camera window
# under the linearised camera y' = g*diag(beta)*M*B x + noise, with an assumed natural-image spectrum.
# All other layers are copied from the source. Several spectrum/rho variants are written as candidate files.
import numpy as np

def A(n): return np.asarray(W[n] if isinstance(W, dict) else getattr(W, n))

M    = A('cam_mix').astype(np.float64)
g    = float(A('cam_gain')[0])
gam  = A('cam_gamma').astype(np.float64)
bl   = A('cam_blur').astype(np.float64)
nz   = A('cam_noise').astype(np.float64)
W1   = A('conv1_w').astype(np.float64)   # [32,3,3,5]
b1   = A('conv1_b').astype(np.float64)

# ---- effective forward slope beta_c: L2 fit of y'(w)=2(1+2w)^gam_c - 2 vs 4*beta*w, uniform w in [-0.5,0.5]
w = np.linspace(-0.5, 0.5, 20001)
yp = 2*(2*(0.5+w))[:,None]**gam[None,:] - 2          # [T,3]
den = (16*w**2).mean()
beta = ((yp*(4*w)[:,None]).mean(0)) / den            # [3]
print('beta fit:', beta)

# noise variance in y' units at mid-grey u=0.5 (clip ignored)
nu = (4*beta)**2 * (nz[0]**2 + 0.5*nz[1]**2)         # [3]
print('nu (y-unit noise var):', nu)

# ---- spectral image model on 128-grid
N = 128
fr = np.fft.fftfreq(N)*2*np.pi
WX = np.repeat(fr[:,None], N, 1); WY = np.repeat(fr[None,:], N, 0)
r = np.arange(-5, 6)
h1 = (bl[None,:]*np.exp(-1j*np.outer(fr, r))).sum(1)  # per-axis response, real (symmetric taps)
H  = np.outer(h1, h1).real                            # separable 2D response
Hc = H.copy()                                         # conj(H)=H

def spectra(w0):
    Q = 1.0/(WX**2 + WY**2 + w0**2)
    Q = Q/ (Q.sum()/N**2)                              # unit DC variance... normalise s(0)=1
    s   = np.real(np.fft.ifft2(Q))                     # x autocov (per-channel)
    sb  = np.real(np.fft.ifft2(Q*Hc*Hc))               # blurred autocov
    sbx = np.real(np.fft.ifft2(Q*Hc))                  # cross cov x vs blurred
    return s, sb, sbx
def cv(mat, dh, dw): return mat[int(dh) % N, int(dw) % N]

# ---- window geometry: offsets (dh-1, dw-2) relative to anchor, dh in 0..2, dw in 0..4
offs = [(dh-1, dw-2) for dh in range(3) for dw in range(5)]   # 15 pixels
chan = [c for c in range(3) for _ in range(15)]
idx  = [(c, dh-1, dw-2) for c in range(3) for (dh, dw) in [(dh,dw) for dh in range(3) for dw in range(5)]]
# careful: build index list (c,dh,dw) with dh in 0..2, dw in 0..4, C-order
trip = [(c, dh, dw) for c in range(3) for dh in range(3) for dw in range(5)]  # 45, order irrelevant
nA = len(trip)

def build(w0, rho_off, ridge=1e-9):
    rho = np.full((3,3), rho_off); np.fill_diagonal(rho, 1.0)
    s, sb, sbx = spectra(w0)
    # A[a,a'] = Cov(y'_a, y'_a')
    A = np.zeros((nA, nA))
    for i,(c1,dh1,dw1) in enumerate(trip):
        q1 = (dh1-1, dw1-2)
        for j,(c2,dh2,dw2) in enumerate(trip):
            q2 = (dh2-1, dw2-2)
            d = (q1[0]-q2[0], q1[1]-q2[1])
            v = g*g*beta[c1]*beta[c2]*(M[c1][:,None]*M[c2][None,:]*rho).sum()*cv(sb, d[0], d[1])
            if i == j: v += nu[c1]
            A[i,j] = v
    # C[o, a'] = Cov(t_o, y'_a')
    C = np.zeros((32, nA))
    for j,(c2,dh2,dw2) in enumerate(trip):
        q2 = (dh2-1, dw2-2)
        # precompute per input-channel cov: Cov(x_c(q), y'_c2(q2)) = g*beta[c2]*sum_c' M[c2,c']*rho[c,c']*sbx(q-q2)
        covxc = np.zeros((3,3))  # [c, dh, dw] later; here per (c, offset)
        # t_o = sum over (c,dh,dw) of W1[o,c,dh,dw]*x_c(2i-1+dh, 2j-2+dw)
        for c in range(3):
            for dh in range(3):
                for dw in range(5):
                    q = (dh-1, dw-2)
                    d = (q[0]-q2[0], q[1]-q2[1])
                    covxc[c, 0] += 0  # placeholder
    # straightforward double loop (45*45*32 small)
    C = np.zeros((32, nA))
    for o in range(32):
        for j,(c2,dh2,dw2) in enumerate(trip):
            q2 = (dh2-1, dw2-2)
            acc = 0.0
            for c in range(3):
                for dh in range(3):
                    for dw in range(5):
                        wq = W1[o, c, dh, dw]
                        if wq == 0: continue
                        q = (dh-1, dw-2)
                        d = (q[0]-q2[0], q[1]-q2[1])
                        acc += wq * g * beta[c2] * (M[c2]*rho[:, c]).sum() * cv(sbx, d[0], d[1])
            C[o, j] = acc
    Ar = A + ridge*np.trace(A)/nA*np.eye(nA)
    K = np.linalg.solve(Ar.T, C.T).T                  # K = C A^{-1}
    return K, A, C

def pack(K):
    new = np.zeros_like(W1)
    for o in range(32):
        for j,(c,dh,dw) in enumerate(trip):
            new[o, c, dh, dw] = K[o, j]
    return new

def save_candidate(conv1_w_new, fname):
    d = {}
    for n in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
              'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
        d[n] = np.asarray(A(n), dtype=np.float64)
    d['conv1_w'] = conv1_w_new.astype(np.float64)
    np.savez(fname, **d)
    print('saved', fname, 'conv1_w absmax %.4g' % np.abs(conv1_w_new).max())

# variants
for tag, (w0, rho_off) in {'w01':(0.1,0.8), 'w025':(0.25,0.8), 'w05':(0.5,0.8), 'w025_rho0':(0.25,0.0)}.items():
    K, A, C = build(w0, rho_off)
    print(tag, 'K absmax %.4g' % np.abs(K).max(), 'K row norms', np.linalg.norm(K,axis=1)[:4])
    save_candidate(pack(K), '/work/cand_%s.npz' % tag)
# baseline: source unchanged
d = {n: np.asarray(A(n), dtype=np.float64) for n in
     ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
      'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
np.savez('/work/cand_src.npz', **d)
print('saved source copy')
