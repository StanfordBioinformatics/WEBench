# WHY: include the residual of the per-tap gamma linearisation (variance from the camera equation under the model's conditional pixel distribution; smooth and cross-channel correlated) as a disturbance covariance in the Wiener design; write tone-only diagnostic TcR to compare against Tc on the same inputs
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def linearise5' not in txt:
    open('/work/camlib3.py','a').write(r'''
def linearise5(W, mdl, ngrid=1201):
    """linearise2 plus sR = rms residual (in x_v units) of the per-tap affine inverse x~ = mX + (g(x)-dY)/abar under the conditional density."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45)); sR = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-1.98, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        a = CXY/VX
        res = EX[...,None] + (gy[None,None,:] - EY[...,None])/a[...,None] - xs[None,None,:]
        abar[:,ks] = a; dY[:,ks] = EY; mX[:,ks] = EX; sR[:,ks] = np.sqrt((pdf*res**2).sum(-1))
    return dict(abar=abar, dY=dY, mX=mX, rho=rho, sR=sR)

def cov_R(CUU, sR):
    sd = np.sqrt(np.diag(CUU)); corr = CUU/np.outer(sd, sd)
    return np.outer(sR, sR)*corr**2
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin = L.linearise5(W, mdl)
print("residual rms of the conditional affine gamma inverse (x_v units), mean over taps: R", lin['sR'][:,:15].mean(1)); print(" G", lin['sR'][:,15:30].mean(1)); print(" B", lin['sR'][:,30:].mean(1))
Rwin = mdl['CPP'][:15,:15]/mdl['Ccol'][0,0]; G = mdl['G']
CUUnb = np.kron(G @ mdl['Ccol'] @ G.T, Rwin); CUPnb = np.kron(G @ mdl['Ccol'], Rwin)
w = np.asarray(W['conv1_w']).reshape(32,45); b = np.asarray(W['conv1_b'])
qR = np.array([np.linalg.solve(CUUnb + L.cov_R(CUUnb, lin['sR'][o]), CUPnb @ w[o]) for o in range(32)])
qexact = np.einsum('ock,cd->odk', w.reshape(32,3,15), np.linalg.inv(G)).reshape(32,45)
sz2 = np.einsum('oi,ij,oj->o', w, mdl['CPP'], w)
gR = np.einsum('oi,io->o', qR, CUPnb @ w.T)/sz2
print("coherent gain of the tone-only design with the residual term:", gR)
print("DC sums per channel exact vs R for chroma units 1, 23, 31, 8:")
for o in (1, 23, 31, 8): print("  unit %2d exact %s  R %s" % (o, qexact[o].reshape(3,15).sum(1), qR[o].reshape(3,15).sum(1)))
m = mdl['m_u'][mdl['chan']]; mu_z = b + w.reshape(32,3,15).sum(2) @ mdl['mu_p']
Wt = qR/lin['abar']; bt = mu_z + (qR*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
L.save_cand(W, '/work/cand_TcR.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt)
print("saved TcR")
