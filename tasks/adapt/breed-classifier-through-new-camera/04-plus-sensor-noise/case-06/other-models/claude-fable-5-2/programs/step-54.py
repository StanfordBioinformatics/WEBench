# WHY: restricted-basis version of the conv2 tone-residual compensation (basis = conv1 channels whose pre-activation variance is at least half explained by local luminance under the model); write tone-only diagnostic TcRC2 to compare with TcR (0.419) and TcRC (0.474)
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def tone_comp3' not in txt:
    open('/work/camlib3.py','a').write(r'''
def tone_comp3(W, mdl, lin, q, CUU=None, CUP=None, delta=None, est_stats=False, rho2_min=0.5, ngrid=401, ridge=1.0, abs_ridge=0.02):
    """Tone-residual compensation with a restricted luminance-pure channel basis. est_stats: use statistics of the estimated units (q, CUU, sensor noise)."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    CUU = mdl['CUU'] if CUU is None else CUU; CUP = mdl['CUP'] if CUP is None else CUP
    chan = mdl['chan']; kc = 15 + 7
    vg = CUU[kc,kc]; sg = np.sqrt(vg); mg = mdl['m_u'][1]
    t = np.linspace(-mdl['lim'][1], mdl['lim'][1], ngrid)
    pt = np.exp(-0.5*((t-mg)/sg)**2); pt /= pt.sum()
    gam_k = CUU[:,kc]/vg; m = mdl['m_u'][chan]; lim_k = mdl['lim'][chan]
    xk = np.clip(m[None,:] + gam_k[None,:]*(t[:,None]-mg), -lim_k[None,:], lim_k[None,:])
    gy = np.stack([gamma_fwd(xk[:,k], mdl['gam'][chan[k]]) for k in range(45)], 1)
    e = lin['mX'][None,:,:] + (gy[:,None,:] - lin['dY'][None,:,:])/lin['abar'][None,:,:] - xk[:,None,:]
    dz = np.einsum('tok,ok->to', e, q)
    if est_stats:
        c = (q @ CUU)[:,kc]/vg
        vtot = np.einsum('oi,ij,oj->o', q, CUU, q) + (q**2*mdl['sn2'][chan][None,:]).sum(1)
        mu0 = mu_z + (0 if delta is None else delta)
    else:
        c = (CUP @ w.T)[kc,:]/vg; vtot = sig_z**2; mu0 = mu_z
    sd = np.sqrt(np.maximum(vtot - c**2*vg, 1e-9))
    rho2 = c**2*vg/vtot
    mu_t = mu0[None,:] + c[None,:]*(t[:,None]-mg)
    r = mu_t/sd[None,:]
    T = norm.cdf(r)*dz
    F = sd[None,:]*norm.pdf(r) + mu_t*norm.cdf(r)
    V = (mu_t**2 + sd[None,:]**2)*norm.cdf(r) + mu_t*sd[None,:]*norm.pdf(r) - F**2
    J = np.where(rho2 >= rho2_min)[0]
    Fm = (pt[:,None]*F).sum(0); Tm = (pt[:,None]*T).sum(0)
    Fc = (F - Fm[None,:])[:,J]; Tc_ = T - Tm[None,:]
    CF = (Fc*pt[:,None]).T @ Fc
    CF = CF + ridge*np.diag((pt[:,None]*V[:,J]).sum(0)) + abs_ridge*np.mean(np.diag(CF))*np.eye(len(J))
    AJ = np.linalg.solve(CF, (Fc*pt[:,None]).T @ Tc_).T          # (32, |J|)
    A = np.zeros((32,32)); A[:,J] = AJ
    a0 = Tm - A @ Fm
    resid = Tc_ - Fc @ AJ.T
    r2 = 1 - (pt[:,None]*resid**2).sum(0)/np.maximum((pt[:,None]*Tc_**2).sum(0), 1e-12)
    return dict(A=A, a0=a0, r2=r2, J=J, rho2=rho2, Trms=np.sqrt((pt[:,None]*T**2).sum(0)))
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin = L.linearise5(W, mdl)
Rwin = mdl['CPP'][:15,:15]/mdl['Ccol'][0,0]; G = mdl['G']
CUUnb = np.kron(G @ mdl['Ccol'] @ G.T, Rwin); CUPnb = np.kron(G @ mdl['Ccol'], Rwin)
w = np.asarray(W['conv1_w']).reshape(32,45); b = np.asarray(W['conv1_b'])
qR = np.array([np.linalg.solve(CUUnb + L.cov_R(CUUnb, lin['sR'][o]), CUPnb @ w[o]) for o in range(32)])
tc = L.tone_comp3(W, mdl, lin, qR, CUU=CUUnb, CUP=CUPnb)
print("luminance-explained variance fraction per unit:", tc['rho2']); print("basis units J:", tc['J'])
print("R2 per unit:", tc['r2']); print("A[:,J] for units 1, 23, 31, 8:"); 
for o in (1, 23, 31, 8): print("  ", o, tc['A'][o, tc['J']], " a0 %.3f" % tc['a0'][o])
print("|A| row sums:", np.abs(tc['A']).sum(1))
V2, b2 = L.apply_comp(W, tc['A'], tc['a0'])
print("conv2 rel change %.4f ; bias change rms %.4f" % (np.linalg.norm(V2-np.asarray(W['conv2_w']))/np.linalg.norm(np.asarray(W['conv2_w'])), np.sqrt(((b2-np.asarray(W['conv2_b']))**2).mean())))
m = mdl['m_u'][mdl['chan']]; mu_z = b + w.reshape(32,3,15).sum(2) @ mdl['mu_p']
Wt = qR/lin['abar']; bt = mu_z + (qR*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
L.save_cand(W, '/work/cand_TcRC2.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt, conv2_w=V2, conv2_b=b2)
print("saved TcRC2")
