# WHY: Evaluate intermediate Wiener designs (sx=0.85/0.9, w0 in {0.2,0.3,0.4,0.6}) on the same truth grid,
# to select a design that is strong across all plausible image models (pure weight/spectrum arithmetic).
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
for k, wt in {'med': np.exp(-0.5*((vv-0.5)/0.25)**2)}.items():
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
trip = [(c,u,v) for c in range(3) for u in range(3) for v in range(5)]
nA = len(trip)
def matrices(w0, sx, rho, beta, nug_g):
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
                        acc += wq*rp*sX(s, (h2-1)-(u-1), (w2-2)-(w_-2))
            C[o,j] = acc
    return A, C
def true_stats(w0t, sxt, rhot):
    Rm = np.full((3,3), rhot)*sxt**2; np.fill_diagonal(Rm, sxt**2)
    s = spectrum(w0t, sxt)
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
    return Pt
truths = [(0.2,0.7,0.8),(0.4,0.7,0.8),(0.4,1.0,0.8),(0.6,1.0,0.8),(0.2,1.0,0.9),(0.8,1.0,0.8),(0.4,0.85,0.8),(0.2,0.85,0.8)]
designs = {'w02sx07':(0.2,0.7), 'w02sx085':(0.2,0.85), 'w03sx085':(0.3,0.85),
           'w04sx085':(0.4,0.85), 'w04sx10':(0.4,1.0), 'w06sx085':(0.6,0.85), 'w02sx09':(0.2,0.9), 'w03sx09':(0.3,0.9)}
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
results = {}
for tag,(w0,sx) in designs.items():
    A, C = matrices(w0, sx, 0.8, betas['med'], nug['med'])
    K = np.linalg.solve(A.T, C.T).T
    expl = []
    for (w0t, sxt, rhot) in truths:
        At, Ct = matrices(w0t, sxt, rhot, betas['med'], nug['med'])
        Pt = true_stats(w0t, sxt, rhot)
        err = Pt - 2*np.einsum('ij,ij->i', K, Ct) + np.einsum('ij,jk,ik->i', K, At, K)
        expl.append(np.median(1-err/Pt))
    results[tag] = (K, expl)
    print('%-9s ' % tag + ' '.join('%.3f' % e for e in expl) + '  min %.3f  mean %.3f' % (min(expl), np.mean(expl)))
# save the most robust few as candidates for probing
for tag in ['w02sx085','w03sx085','w04sx085','w03sx09']:
    K = results[tag][0]
    new = np.zeros((32,3,3,5))
    for j,(c,u,v) in enumerate(trip):
        new[:,c,u,v] = K[:,j]
    d = {n: base[n].astype(np.float64) for n in names}
    d['conv1_w'] = new
    np.savez('/work/cand_%s.npz' % tag, **d)
    print('saved cand_%s, |K|max %.2f' % (tag, np.abs(new).max()))
