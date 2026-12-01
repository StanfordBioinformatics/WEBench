# WHY: Fix the broadcasting bug in the beta fit (denominator became a [T,T] matrix), then rebuild all
# Wiener conv1 candidates with correct beta, correct camera model, and proper diagnostics.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma']
bl = base['cam_blur']; nz = base['cam_noise']
W1 = base['conv1_w']; b1 = base['conv1_b']

# ---- beta: L2 fit of y'(v) = 2(2v)^gam - 2 (x-units) vs beta*4(v-0.5), under intensity distributions
vv = np.linspace(0.001, 0.999, 20001)
yp = 2*(2*vv[:,None])**gam[None,:] - 2      # [T,3] y' in x-units
xp = 4*(vv-0.5)                              # [T]   x-units of v
def fit(wt):
    wt = wt/wt.sum()
    num = (wt[:,None]*yp*xp[:,None]).sum(0)
    den = (wt*xp**2).sum()
    beta = num/den
    res = yp - beta[None,:]*xp[:,None]
    nug = (wt[:,None]*res**2).sum(0)
    return beta, nug
dists = {'unif': np.ones_like(vv),
         'med':  np.exp(-0.5*((vv-0.5)/0.25)**2),
         'nar':  np.exp(-0.5*((vv-0.5)/0.15)**2)}
betas, nug = {}, {}
for k in dists:
    betas[k], nug[k] = fit(dists[k])
    print('%s: beta=%s  gamma-resid sd=%s  Var(y')=%s' %
          (k, np.round(betas[k],4), np.round(np.sqrt(nug[k]),4),
           np.round((dists[k]/dists[k].sum())[:,None].T@yp**2,3)[0]))
nu_sensor = (4*gam)**2 * (nz[0]**2 + nz[1]**2*0.5)
print('sensor noise var in y-units:', np.round(nu_sensor,5))

# ---- spectrum
N = 128
fr = np.fft.fftfreq(N)*2*np.pi
WX = np.repeat(fr[:,None], N, 1); WY = np.repeat(fr[None,:], N, 0)
def spectrum(w0, sx):
    S = 1.0/(WX**2+WY**2+w0**2)
    S = S/(S.sum()/N**2)*sx**2
    return np.real(np.fft.ifft2(S))
hb = np.zeros(21)
for tau in range(-10,11):
    t = 0.0
    for i in range(11):
        j = i+tau
        if 0 <= j < 11: t += bl[i]*bl[j]
    hb[tau+10] = t
def sB(s, dh, dw):
    t = 0.0
    for tau in range(-10,11): t += hb[tau+10]*s[(dh+tau)%N, dw%N]
    return t
def sX(s, dh, dw):
    t = 0.0
    for u in range(-5,6): t += bl[u+5]*s[(dh+u)%N, dw%N]
    return t
trip = [(c,u-1,v-2) for c in range(3) for u in range(3) for v in range(5)]
nA = len(trip)

def build(w0, sx, rho, beta, nug_g):
    Rm = np.full((3,3), rho)*sx**2; np.fill_diagonal(Rm, sx**2)
    s = spectrum(w0, sx)
    P = np.diag(beta)@(g*M)                  # y' colour transform (no blur)
    PR = P@Rm@P.T
    nu = nu_sensor + nug_g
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
Pm = np.diag(betas['med'])@(g*M)
cands['inv'] = np.einsum('ocuv,cd->oduv', W1, np.linalg.inv(Pm))
print('inv |K|max %.2f' % np.abs(cands['inv']).max())
for tag, (w0, sx, bk) in {'w01':(0.1,0.7,'med'), 'w02':(0.2,0.7,'med'), 'w04':(0.4,0.7,'med'),
                          'w02n':(0.2,0.7,'nar'), 'w02u':(0.2,0.7,'unif'), 'w04sx1':(0.4,1.0,'med')}.items():
    K, Pt, err = build(w0, sx, 0.8, betas[bk], nug[bk])
    cands[tag] = K
    print('%s: explained median %.3f worst %.3f, |K|max %.2f' %
          (tag, np.median(1-err/Pt), np.min(1-err/Pt), np.abs(K).max()))

names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
for tag, K in cands.items():
    d = {n: base[n].astype(np.float64) for n in names}
    d['conv1_w'] = np.asarray(K, dtype=np.float64)
    np.savez('/work/cand_%s.npz' % tag, **d)
np.savez('/work/cand_src.npz', **{n: base[n].astype(np.float64) for n in names})
print('saved all candidates')
