# WHY: Build Wiener-adapted conv1 candidates. Target t = W1*x (source conv1 preacts, anchor-aligned),
# estimate from the 15-pixel window of the linearised camera image y' = D_beta g M B x + n.
# A = Cov(window of y'), C = Cov(t, window); K = C A^{-1}. Variants: assumed spectrum cutoff w0,
# signal variance sigma_x, and beta (linearised gamma slope) fit under different intensity distributions.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma']
bl = base['cam_blur']; nz = base['cam_noise']
W1 = base['conv1_w']; b1 = base['conv1_b']

# ---- beta: L2 fit of y'(v) = 2(2v)^gam - 2 vs beta*4(v-0.5), under intensity distributions
vv = np.linspace(0.001, 0.999, 20001)
yp = 2*(2*vv[:,None])**gam[None,:] - 2     # y' in x-units [T,3]
xp = 4*(vv-0.5)[:,None]                    # x-units of v [T,1]
dists = {'unif': np.ones_like(vv),
         'med':  np.exp(-0.5*((vv-0.5)/0.25)**2),
         'nar':  np.exp(-0.5*((vv-0.5)/0.15)**2)}
betas, nug = {}, {}
for k, wt in dists.items():
    wt = wt/wt.sum()
    beta = (wt[:,None]*(yp*xp)).sum(0)/ (wt*xp**2).sum()
    res = yp - beta[None,:]*xp
    betas[k] = beta; nug[k] = (wt[:,None]*res**2).sum(0)
    print('%s: beta=%s  resid sd=%s' % (k, np.round(beta,4), np.round(np.sqrt(nug[k]),4)))
# sensor noise in y'-units at mid-grey: dy'/dv = 4*gam*(2v)^(gam-1)
slope_mid = 4*gam
nu_sensor = slope_mid**2 * (nz[0]**2 + nz[1]**2*0.5)
print('sensor noise sd in y-units:', np.round(np.sqrt(nu_sensor),4))

# ---- spectrum model on 128-grid
N = 128
fr = np.fft.fftfreq(N)*2*np.pi
WX = np.repeat(fr[:,None], N, 1); WY = np.repeat(fr[None,:], N, 0)
def spectrum(w0, sigma_x):
    S = 1.0/(WX**2+WY**2+w0**2)
    S = S/ (S.sum()/N**2) * sigma_x**2      # per-channel variance = sigma_x^2
    return np.real(np.fft.ifft2(S))         # s(dh,dw), s(0,0)=sigma_x^2
r = np.arange(-5,6)
hb = np.array([ (bl*np.roll(bl, -tau) ).sum() if tau<=0 else (bl*np.roll(bl, tau)).sum() for tau in range(-10,11)])  # careful
# recompute hb properly: hb(tau) = sum_t h(t) h(t+tau), taps indexed -5..5
hb = np.zeros(21)
for tau in range(-10,11):
    tot = 0.0
    for i in range(11):
        j = i + tau
        if 0 <= j < 11: tot += bl[i]*bl[j]
    hb[tau+10] = tot
def sB(s, dh, dw):  # Cov(Bx(q), Bx(q+dh,dw))
    tot = 0.0
    for tau in range(-10,11): tot += hb[tau+10]*s[(dh+tau)%N, dw%N]
    return tot
def sX(s, dh, dw):  # Cov(x(q), Bx(q+dh,dw)) = sum_t h(t) s(dh+t, dw)
    tot = 0.0
    for t in range(-5,6): tot += bl[t+5]*s[(dh+t)%N, dw%N]
    return tot

trip = [(c,u-1,v-2) for c in range(3) for u in range(3) for v in range(5)]   # (channel, dh, dw) offsets
nA = len(trip)

def build(w0, sigma_x, rho, beta, nug_gamma, use_gamma_noise=True):
    Rm = np.full((3,3), rho); np.fill_diagonal(Rm, 1.0)
    Rm = Rm*sigma_x**2
    s = spectrum(w0, sigma_x)
    nu = nu_sensor.copy()
    if use_gamma_noise: nu = nu + nug_gamma
    P = np.zeros((3,3)); P = (np.diag(beta)@ (g*M))          # y' colour = P @ x colour
    PR = P@Rm@P.T                                            # colour-cov of (linear) y' before blur+noise
    A = np.zeros((nA,nA))
    for i,(c1,dh1,dw1) in enumerate(trip):
        for j,(c2,dh2,dw2) in enumerate(trip):
            v = PR[c1,c2]*sB(s, dh2-dh1, dw2-dw1)
            if i==j: v += nu[c1]
            A[i,j] = v
    C = np.zeros((32,nA))
    for o in range(32):
        for j,(c2,dh2,dw2) in enumerate(trip):
            acc = 0.0
            for c in range(3):
                for u in range(3):
                    for w_ in range(5):
                        wq = W1[o,c,u,w_]
                        if wq==0: continue
                        acc += wq*beta[c2]*g*M[c2,c]*Rm[c,c2]*sX(s, dh2-(u-1), dw2-(w_-2))
            C[o,j] = acc
    K = np.linalg.solve(A.T, C.T).T
    # diagnostics: Var(t_o), error var
    Pt = np.zeros(32)
    for o in range(32):
        acc = 0.0
        for c in range(3):
            for u in range(3):
                for w_ in range(5):
                    for c2 in range(3):
                        for u2 in range(3):
                            for w2 in range(5):
                                a=W1[o,c,u,w_]; b=W1[o,c2,u2,w2]
                                if a==0 or b==0: continue
                                acc += a*b*Rm[c,c2]*s[(u2-u)%N,(w2-w_)%N]
        Pt[o] = acc
    err = Pt - 2*np.einsum('ij,ij->i', K, C) + np.einsum('ij,jk,ik->i', K, A, K)
    return K, Pt, err

cands = {}
# exact colour/gain/gamma-linear inverse, no deblur: K[o,c2] = sum_c W1[o,c] P^{-1}[c,c2]
P = np.diag(betas['med'])@(g*M)
Pinv = np.linalg.inv(P)
Kinv = np.einsum('ocuv,cd->oduv', W1, Pinv)
cands['inv'] = Kinv
for tag, (w0, sx, bk) in {'w02':(0.2,0.7,'med'), 'w04':(0.4,0.7,'med'), 'w02n':(0.2,0.7,'nar'),
                          'w02u':(0.2,0.7,'unif'), 'w04sx1':(0.4,1.0,'med')}.items():
    K, Pt, err = build(w0, sx, 0.8, betas[bk], nug[bk])
    cands[tag] = K
    print('%s: Var(t) median %.3f, err median %.3f -> explained %.3f (worst %.3f), |K|max %.2f' %
          (tag, np.median(Pt), np.median(err), np.median(1-err/Pt), np.min(1-err/Pt), np.abs(K).max()))
print('inv: |K|max %.2f' % np.abs(Kinv).max())

names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
for tag, K in cands.items():
    d = {n: base[n].astype(np.float64) for n in names}
    d['conv1_w'] = np.asarray(K, dtype=np.float64)
    np.savez('/work/cand_%s.npz' % tag, **d)
    print('saved cand_%s' % tag)
np.savez('/work/cand_src.npz', **{n: base[n].astype(np.float64) for n in names})
print('saved cand_src')
