# WHY: Rebuild all Wiener conv1 candidates with correct packing: K[o, j] with j = c*15 + kh*5 + kw maps to
# conv1_w[o, c, kh, kw]; save valid npz candidates and verify shapes.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma']
bl = base['cam_blur']; nz = base['cam_noise']
W1 = base['conv1_w']

vv = np.linspace(0.001, 0.999, 20001)
yp = 2*(2*vv[:,None])**gam[None,:] - 2
xp = 4*(vv-0.5)
def fit(wt):
    wt = wt/wt.sum()
    beta = (wt[:,None]*yp*xp[:,None]).sum(0)/((wt*xp**2).sum())
    res = yp - beta[None,:]*xp[:,None]
    return beta, (wt[:,None]*res**2).sum(0)
betas, nug = {}, {}
for k, wt in {'unif': np.ones_like(vv), 'med': np.exp(-0.5*((vv-0.5)/0.25)**2),
              'nar': np.exp(-0.5*((vv-0.5)/0.15)**2)}.items():
    betas[k], nug[k] = fit(wt)
nu_sensor = (4*gam)**2 * (nz[0]**2 + nz[1]**2*0.5)

N = 128
fr = np.fft.fftfreq(N)*2*np.pi
WX = np.repeat(fr[:,None], N, 1); WY = np.repeat(fr[None,:], N, 0)
def spectrum(w0, sx):
    S = 1.0/(WX**2+WY**2+w0**2)
    return np.real(np.fft.ifft2(S/(S.sum()/N**2)*sx**2))
hb = np.zeros(21)
for tau in range(-10,11):
    t = 0.0
    for i in range(11):
        j = i+tau
        if 0 <= j < 11: t += bl[i]*bl[j]
    hb[tau+10] = t
def sB(s, dh, dw):
    return sum(hb[tau+10]*s[(dh+tau)%N, dw%N] for tau in range(-10,11))
def sX(s, dh, dw):
    return sum(bl[u+5]*s[(dh+u)%N, dw%N] for u in range(-5,6))
trip = [(c,u,v) for c in range(3) for u in range(3) for v in range(5)]   # (c, kh, kw)
nA = len(trip)

def build(w0, sx, rho, beta, nug_g):
    Rm = np.full((3,3), rho)*sx**2; np.fill_diagonal(Rm, sx**2)
    s = spectrum(w0, sx)
    P = np.diag(beta)@(g*M)
    PR = P@Rm@P.T
    RP = Rm@P.T
    nu = nu_sensor + nug_g
    A = np.zeros((nA,nA))
    for i,(c1,h1,w1) in enumerate(trip):
        for j,(c2,h2,w2) in enumerate(trip):
            v = PR[c1,c2]*sB(s, h2-h1, w2-w1)
            if i==j: v += nu[c1]
            A[i,j] = v
    C = np.zeros((32,nA))
    for o in range(32):
        for j,(c2,h2,w2) in enumerate(trip):
            acc = 0.0
            for c in range(3):
                rp = RP[c,c2]
                if rp==0: continue
                for u in range(3):
                    for w_ in range(5):
                        wq = W1[o,c,u,w_]
                        if wq==0: continue
                        # x-offset of kernel pos (u,w_): (u-1, w_-2); camera pos (h2,w2): (h2-1, w2-2)
                        acc += wq*rp*sX(s, (h2-1)-(u-1), (w2-2)-(w_-2))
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

def pack(K):
    new = np.zeros((32,3,3,5))
    for j,(c,u,v) in enumerate(trip):
        new[:,c,u,v] = K[:,j]
    return new

names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
cands = {}
Pm = np.diag(betas['med'])@(g*M)
cands['inv'] = np.einsum('ocuv,cd->oduv', W1, np.linalg.inv(Pm))
for tag, (w0, sx, bk) in {'w01':(0.1,0.7,'med'), 'w02':(0.2,0.7,'med'), 'w04':(0.4,0.7,'med'),
                          'w02n':(0.2,0.7,'nar'), 'w02u':(0.2,0.7,'unif'), 'w04sx1':(0.4,1.0,'med'),
                          'w06':(0.6,0.7,'med'), 'w02r0':(0.2,0.7,'med')}.items():
    rho = 0.0 if tag.endswith('r0') else 0.8
    K, Pt, err = build(w0, sx, rho, betas[bk], nug[bk])
    cands[tag] = pack(K)
    print('%s: explained median %.3f worst %.3f, |K|max %.2f' %
          (tag, np.median(1-err/Pt), np.min(1-err/Pt), np.abs(K).max()))
print('inv |K|max %.2f' % np.abs(cands['inv']).max())
for tag, Kw in cands.items():
    assert Kw.shape == (32,3,3,5), (tag, Kw.shape)
    d = {n: base[n].astype(np.float64) for n in names}
    d['conv1_w'] = np.asarray(Kw, dtype=np.float64)
    np.savez('/work/cand_%s.npz' % tag, **d)
# also save a variance-matched variant of the best
K, Pt, err = build(0.4, 1.0, 0.8, betas['med'], nug['med'])
Vh = np.einsum('ij,jk,ik->i', K, np.einsum('ij,jk->ik', K, np.zeros((45,45))+0) , K) if False else None
# recompute Vh properly: Var(t_hat) = K A K^T diag
Afull = None
Rm = np.full((3,3), 0.8); np.fill_diagonal(Rm, 1.0)
s = spectrum(0.4, 1.0)
P = np.diag(betas['med'])@(g*M); PR = P@Rm@P.T
nu = nu_sensor + nug['med']
A = np.zeros((nA,nA))
for i,(c1,h1,w1) in enumerate(trip):
    for j,(c2,h2,w2) in enumerate(trip):
        v = PR[c1,c2]*sB(s, h2-h1, w2-w1)
        if i==j: v += nu[c1]
        A[i,j] = v
Vh = np.einsum('ij,jk,ik->i', K, A, K)
sc = np.sqrt(np.maximum(Pt,1e-12)/np.maximum(Vh,1e-12))
Kvm = pack(K*sc[:,None])
d = {n: base[n].astype(np.float64) for n in names}
d['conv1_w'] = Kvm
np.savez('/work/cand_w04vm.npz', **d)
print('w04vm |K|max %.2f, scale factors median %.3f' % (np.abs(Kvm).max(), np.median(sc)))
d = {n: base[n].astype(np.float64) for n in names}
np.savez('/work/cand_src.npz', **d)
print('all candidates saved with valid shapes')
