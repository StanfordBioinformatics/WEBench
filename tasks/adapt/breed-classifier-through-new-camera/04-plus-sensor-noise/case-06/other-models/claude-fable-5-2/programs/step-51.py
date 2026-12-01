# WHY: build the conv2-level tone-residual compensation from weights + model (expected rectified error of each conv1 unit given local luminance, projected on the conv1 channels' conditional means, regularised by their conditional variances) and write the tone-only diagnostic TcRC = TcR conv1 + compensated conv2
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def tone_comp' not in txt:
    open('/work/camlib3.py','a').write(r'''
def tone_comp(W, mdl, lin, q, CUU=None, CUP=None, ngrid=401, ridge=1.0, mu_shift=None):
    """Returns A (32x32), a0 (32): predicted mean rectified tone error of unit o given local luminance ~ a0[o] + sum_j A[o,j] f_j."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    if mu_shift is not None: mu_z = mu_z + mu_shift
    CUU = mdl['CUU'] if CUU is None else CUU; CUP = mdl['CUP'] if CUP is None else CUP
    chan = mdl['chan']; kc = 15 + 7                      # centre green tap
    vg = CUU[kc,kc]; sg = np.sqrt(vg); mg = mdl['m_u'][1]
    t = np.linspace(-mdl['lim'][1], mdl['lim'][1], ngrid)
    pt = np.exp(-0.5*((t-mg)/sg)**2); pt /= pt.sum()
    gam_k = CUU[:,kc]/vg                                  # regression of each tap value on the centre green value
    m = mdl['m_u'][chan]
    xk = m[None,:] + gam_k[None,:]*(t[:,None]-mg)         # (ngrid,45) conditional mean tap values
    lim_k = mdl['lim'][chan]; xk = np.clip(xk, -lim_k[None,:], lim_k[None,:])
    gy = np.stack([gamma_fwd(xk[:,k], mdl['gam'][chan[k]]) for k in range(45)], 1)     # (ngrid,45)
    # per-unit error of the affine inverse at the conditional-mean tap values
    e = lin['mX'][None,:,:] + (gy[:,None,:] - lin['dY'][None,:,:])/lin['abar'][None,:,:] - xk[:,None,:]   # (ngrid,32,45)
    dz = np.einsum('tok,ok->to', e, q)                    # (ngrid,32)
    c = (CUP @ w.T)[kc,:]/vg                              # (32,) regression of z_o on centre green
    sd = np.sqrt(np.maximum(sig_z**2 - c**2*vg, 1e-9))
    mu_t = mu_z[None,:] + c[None,:]*(t[:,None]-mg)        # (ngrid,32)
    P = norm.cdf(mu_t/sd[None,:])
    T = P*dz
    r = mu_t/sd[None,:]
    F = sd[None,:]*norm.pdf(r) + mu_t*norm.cdf(r)
    V = (mu_t**2 + sd[None,:]**2)*norm.cdf(r) + mu_t*sd[None,:]*norm.pdf(r) - F**2
    Fm = (pt[:,None]*F).sum(0); Tm = (pt[:,None]*T).sum(0)
    Fc = F - Fm[None,:]; Tc_ = T - Tm[None,:]
    CF = (Fc*pt[:,None]).T @ Fc + ridge*np.diag((pt[:,None]*V).sum(0))
    CFT = (Fc*pt[:,None]).T @ Tc_                         # (32 j, 32 o)
    A = np.linalg.solve(CF, CFT).T                        # (o, j)
    a0 = Tm - A @ Fm
    resid = Tc_ - Fc @ A.T
    r2 = 1 - (pt[:,None]*resid**2).sum(0)/np.maximum((pt[:,None]*Tc_**2).sum(0), 1e-12)
    return dict(A=A, a0=a0, r2=r2, Trms=np.sqrt((pt[:,None]*T**2).sum(0)), t=t, T=T, dz=dz, P=P)

def apply_comp(W, A, a0):
    V = np.asarray(W['conv2_w']); b2 = np.asarray(W['conv2_b'])
    Vn = V - np.einsum('qoyx,oj->qjyx', V, A)
    bn = b2 - np.einsum('qoyx,o->q', V, a0)
    return Vn, bn
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin = L.linearise5(W, mdl)
Rwin = mdl['CPP'][:15,:15]/mdl['Ccol'][0,0]; G = mdl['G']
CUUnb = np.kron(G @ mdl['Ccol'] @ G.T, Rwin); CUPnb = np.kron(G @ mdl['Ccol'], Rwin)
w = np.asarray(W['conv1_w']).reshape(32,45); b = np.asarray(W['conv1_b'])
qR = np.array([np.linalg.solve(CUUnb + L.cov_R(CUUnb, lin['sR'][o]), CUPnb @ w[o]) for o in range(32)])
tc = L.tone_comp(W, mdl, lin, qR, CUU=CUUnb, CUP=CUPnb)
sig_z = L.unit_stats(W, mdl)[3]
print("rms of expected rectified tone error per unit (relative to sig_z):", tc['Trms']/sig_z)
print("fraction explained by the channel basis (R2):", tc['r2'])
print("|A| row sums:", np.abs(tc['A']).sum(1)); print("max |A| %.3f ; a0 %s" % (np.abs(tc['A']).max(), tc['a0']))
i = [0, 100, 200, 300, 400]
print("t grid points", tc['t'][i]); 
for o in (1, 23, 31, 8, 30, 14, 0):
    print("unit %2d: dz(t) %s  P(t) %s" % (o, tc['dz'][i,o], tc['P'][i,o]))
V2, b2 = L.apply_comp(W, tc['A'], tc['a0'])
print("conv2 change: rel Frobenius %.4f ; bias change rms %.4f (bias std %.3f)" % (np.linalg.norm(V2-np.asarray(W['conv2_w']))/np.linalg.norm(np.asarray(W['conv2_w'])), np.sqrt(((b2-np.asarray(W['conv2_b']))**2).mean()), np.asarray(W['conv2_b']).std()))
m = mdl['m_u'][mdl['chan']]; mu_z = b + w.reshape(32,3,15).sum(2) @ mdl['mu_p']
Wt = qR/lin['abar']; bt = mu_z + (qR*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
L.save_cand(W, '/work/cand_TcRC.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt, conv2_w=V2, conv2_b=b2)
print("saved TcRC")
