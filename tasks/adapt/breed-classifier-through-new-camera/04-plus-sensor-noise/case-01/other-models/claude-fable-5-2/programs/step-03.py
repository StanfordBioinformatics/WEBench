# WHY: decompose the unrecoverable conv1 variance (analytic Gaussian-prior calculation from weights + camera equations): limited 3x5 support vs sensor noise, and the noise share of each LMMSE response
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)

def lagmat(S, posA, posB):
    N = S.shape[0]; r = np.real(np.fft.ifft2(S))
    P = np.zeros((len(posA), len(posB)))
    for i, (a, b) in enumerate(posA):
        for j, (c, d) in enumerate(posB):
            P[i, j] = r[(a-c) % N, (b-d) % N]
    return P

def rho2_window(prior, hy, hx, noise=True):
    S, H = L.prior_corr(prior['eta'], prior['omega0'])
    v0 = np.real(np.fft.ifft2(S))[0, 0]
    posP = [(a, b) for a in (-1, 0, 1) for b in (-2, -1, 0, 1, 2)]
    posY = [(a, b) for a in range(-hy, hy+1) for b in range(-hx, hx+1)]
    P0 = lagmat(S, posP, posP)/v0; P1 = lagmat(S*H, posP, posY)/v0; P2 = lagmat(S*H*H, posY, posY)/v0
    R = L.build(prior)
    C = R['C']; gM = L.G*L.M; kap = R['kap']; D = R['D'] if noise else R['D']*1e-6
    Rpp = np.kron(C, P0); Rpy = np.kron(C @ gM.T @ np.diag(kap), P1)
    Ryy = np.kron(np.diag(kap) @ gM @ C @ gM.T @ np.diag(kap), P2) + np.kron(np.diag(D), np.eye(len(posY)))
    K = L.SRC['conv1_w'].reshape(32, 45)
    Kp = K @ Rpy @ np.linalg.inv(Ryy)
    varz = np.einsum('ki,ij,kj->k', K, Rpp, K); vare = np.einsum('ki,ij,kj->k', Kp, Rpy.T, K)
    return vare/varz

for eta in (2.0, 2.5):
    pr = dict(L.DEFAULT_PRIOR); pr['eta'] = eta
    print("=== eta", eta)
    for (hy, hx) in ((1, 2), (2, 3), (3, 4), (5, 6)):
        print(" window %dx%d  noise: " % (2*hy+1, 2*hx+1), rho2_window(pr, hy, hx, True))
        print(" window %dx%d  no-noise:" % (2*hy+1, 2*hx+1), rho2_window(pr, hy, hx, False))
    R = L.build(pr)
    Kp = R['Kp']
    noisepart = np.einsum('ki,ij,kj->k', Kp, np.kron(np.diag(R['D']), np.eye(15)), Kp)
    print(" noise share of Var(zhat):", noisepart/R['vare'])
    print(" noise sd of zhat:", np.sqrt(noisepart), "\n sd zhat:", np.sqrt(R['vare']), "\n sd z:", np.sqrt(R['varz']))
# spectral character of each source filter: fraction of kernel energy by spatial frequency band (pure weight analysis)
K = L.SRC['conv1_w']
F = np.abs(np.fft.fft2(K, s=(16, 16)))**2   # [32,3,16,16]
w = 2*np.pi*np.fft.fftfreq(16); wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2+wy**2)
E = F.sum(1)
tot = E.sum((1, 2))
print("kernel energy fraction |w|<0.8:", (E*(rad < 0.8)).sum((1, 2))/tot)
print("kernel energy fraction 0.8<=|w|<1.8:", (E*((rad >= 0.8) & (rad < 1.8))).sum((1, 2))/tot)
print("kernel energy fraction |w|>=1.8:", (E*(rad >= 1.8)).sum((1, 2))/tot)
