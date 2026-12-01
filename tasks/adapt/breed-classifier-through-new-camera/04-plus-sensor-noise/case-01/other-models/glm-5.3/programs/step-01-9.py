# WHY: Independent sanity recheck of the design geometry and regression orientation (no network run):
# (1) confirm window alignment between candidate conv1 on y' and source conv1 on x; (2) verify the Wiener K
# approximately inverts the linearised camera on the DC/low-frequency content (where most power is);
# (3) confirm K applied to the camera model reproduces W1 with small residual on a synthetic spectral field.
import numpy as np

def A(n): return np.asarray(W[n] if isinstance(W, dict) else getattr(W, n))
M = A('cam_mix').astype(np.float64); g = float(A('cam_gain')[0])
gam = A('cam_gamma').astype(np.float64); bl = A('cam_blur').astype(np.float64)
nz = A('cam_noise').astype(np.float64)
W1 = A('conv1_w').astype(np.float64)
ans = np.load('/work/answer.npz')
K = ans['conv1_w']  # [32,3,3,5] candidate conv1

# --- (1) geometry: source conv1 output (i,j) uses x[2i-1+dh, 2j-2+dw]; candidate uses y'[2i-1+dh, 2j-2+dw].
# Same offsets -> aligned. (Both use padding (1,2), stride 2, kernel 3x5.) OK by construction.

# --- (2),(3) Monte-Carlo check on a synthetic stationary field (pure weight arithmetic, no network):
rng = np.random.default_rng(7)
Nn = 64
f = np.fft.fftfreq(Nn)*2*np.pi
P = 1.0/((f[:,None]**2+f[None,:]**2)+0.25**2)
P /= P.sum()/Nn**2
h = (bl[None,:]*np.exp(-1j*np.outer(f, np.arange(-5,6)))).sum(1).real
H = np.outer(h,h)
rho = np.full((3,3), 0.8); np.fill_diagonal(rho, 1.0)
L = np.linalg.cholesky(rho)

def field():
    z = rng.normal(size=(Nn,Nn))
    Z = np.fft.fft2(z)
    X = []
    for c in range(3):
        Zc = np.fft.fft2(rng.normal(size=(Nn,Nn)))
        X.append(np.real(np.fft.ifft2(np.sqrt(P)*Zc)))
    X = np.array(X)   # spatially white across channels
    X = np.einsum('cd,dhw->chw', L, X)  # impose channel correlation
    return X

# forward linearised camera (circular for test): y' = g * diag(beta) M B x + noise
w = np.linspace(-0.5,0.5,20001)
yp = 2*(2*(0.5+w))[:,None]**gam[None,:]-2
beta = ((yp*(4*w)[:,None]).mean(0))/(16*w**2).mean()
nu = (4*beta)**2*(nz[0]**2+0.5*nz[1]**2)

def fwd(X):
    XB = np.fft.ifft2(np.fft.fft2(X, axes=(1,2))*H[None], axes=(1,2)).real
    U = g*np.einsum('co,ohw->chw', M, XB)
    Y = beta[:,None,None]*U
    Y = Y + rng.normal(size=Y.shape)*np.sqrt(nu)[:,None,None]
    return Y

def conv_ref(F, Kk, pad_h=1, pad_w=2, stride=2):
    # cross-correlation with zero padding, Kk [O,C,kh,kw]
    O,C,kh,kw = Kk.shape
    Fp = np.pad(F, ((0,0),(pad_h,pad_h),(pad_w,pad_w)))
    Ho = (F.shape[1]+2*pad_h-kh)//stride+1
    Wo = (F.shape[2]+2*pad_w-kw)//stride+1
    out = np.zeros((O,Ho,Wo))
    for o in range(O):
        acc = np.zeros((Ho,Wo))
        for c in range(C):
            for dh in range(kh):
                for dw in range(kw):
                    acc += Kk[o,c,dh,dw]*Fp[c, dh:dh+Ho*stride:stride, dw:dw+Wo*stride:stride]
        out[o] = acc
    return out

errs, sigs = [], []
for _ in range(3):
    X = field()
    Y = fwd(X)
    t  = conv_ref(X, W1)          # source conv1 preact (no bias)
    th = conv_ref(Y, K)           # candidate conv1 preact (no bias)
    errs.append(((t-th)**2).mean()); sigs.append((t**2).mean())
print('preact signal power %.4f, residual %.4f -> variance explained %.3f' %
      (np.mean(sigs), np.mean(errs), 1-np.mean(errs)/np.mean(sigs)))
print('correlation(t, t_hat) overall: %.4f' % np.corrcoef(t.ravel(), th.ravel())[0,1])
