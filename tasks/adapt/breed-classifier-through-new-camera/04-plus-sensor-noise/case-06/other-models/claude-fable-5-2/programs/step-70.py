# WHY: pre-stated variant of the activity-conditional gamma linearisation: condition on the unit being clearly active (z > 0.5 sigma_z, and z > 1.0 sigma_z) instead of z > 0; write tone-only diagnostics to compare with TcR on the same inputs
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def linearise6' not in txt:
    open('/work/camlib3.py','a').write(r'''
def linearise6(W, mdl, shift=0.0, ngrid=1201):
    """linearise5 with the conditioning event z > shift*sigma_z (shift=0 reproduces linearise5)."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z + shift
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
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W)
l0 = L.linearise6(W, mdl, 0.0); l5 = L.linearise5(W, mdl); print("shift=0 reproduces linearise5:", np.abs(l0['abar']-l5['abar']).max(), np.abs(l0['sR']-l5['sR']).max())
Rwin = mdl['CPP'][:15,:15]/mdl['Ccol'][0,0]; G = mdl['G']
CUUnb = np.kron(G @ mdl['Ccol'] @ G.T, Rwin); CUPnb = np.kron(G @ mdl['Ccol'], Rwin)
w = np.asarray(W['conv1_w']).reshape(32,45); b = np.asarray(W['conv1_b'])
m = mdl['m_u'][mdl['chan']]; mu_z = b + w.reshape(32,3,15).sum(2) @ mdl['mu_p']
for shift, tag in [(0.5, 'TcR_s05'), (1.0, 'TcR_s10')]:
    lin = L.linearise6(W, mdl, shift)
    qR = np.array([np.linalg.solve(CUUnb + L.cov_R(CUUnb, lin['sR'][o]), CUPnb @ w[o]) for o in range(32)])
    Wt = qR/lin['abar']; bt = mu_z + (qR*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt)
    print(tag, "abar G-taps mean per unit:", lin['abar'][:,15:30].mean(1))
    print(tag, "residual rms G-taps mean:", lin['sR'][:,15:30].mean(1))
print("shift 0 abar G:", l5['abar'][:,15:30].mean(1))
