# WHY: quantify TcRC vs TcR, and write full-pipeline candidates F1 (M2dR conv1 + conv2 tone-residual compensation) and F2 (F1 + compensation of the luminance-dependent noise-rectification excess), all computed from weights, prior and camera equations
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def tone_comp2' not in txt:
    open('/work/camlib3.py','a').write(r'''
def tone_comp2(W, mdl, lin, q, delta, noise_term=False, ngrid=401, ridge=1.0, k_gsm=1.0):
    """Full-pipeline version: statistics of the estimated units (signal part + sensor noise); optional luminance-dependent noise-rectification term."""
    from scipy.stats import gamma as gdist
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    CUU = mdl['CUU']; chan = mdl['chan']; kc = 15 + 7
    vg = CUU[kc,kc]; sg = np.sqrt(vg); mg = mdl['m_u'][1]
    t = np.linspace(-mdl['lim'][1], mdl['lim'][1], ngrid)
    pt = np.exp(-0.5*((t-mg)/sg)**2); pt /= pt.sum()
    gam_k = CUU[:,kc]/vg; m = mdl['m_u'][chan]
    lim_k = mdl['lim'][chan]
    xk = np.clip(m[None,:] + gam_k[None,:]*(t[:,None]-mg), -lim_k[None,:], lim_k[None,:])
    gy = np.stack([gamma_fwd(xk[:,k], mdl['gam'][chan[k]]) for k in range(45)], 1)
    e = lin['mX'][None,:,:] + (gy[:,None,:] - lin['dY'][None,:,:])/lin['abar'][None,:,:] - xk[:,None,:]
    dz = np.einsum('tok,ok->to', e, q)
    c = (q @ CUU)[:,kc]/vg
    v_sig = np.einsum('oi,ij,oj->o', q, CUU, q); sn2k = mdl['sn2'][chan]
    v_n = (q**2*sn2k[None,:]).sum(1)
    vs_c = np.maximum(v_sig - c**2*vg, 1e-9)              # conditional signal variance of the estimate given t
    sd = np.sqrt(vs_c + v_n)
    mu_t = (mu_z + delta)[None,:] + c[None,:]*(t[:,None]-mg)
    r = mu_t/sd[None,:]
    P = norm.cdf(r)
    T = P*dz
    if noise_term:
        gp = np.stack([mdl['gam'][chan[k]]*(1 + xk[:,k]/2)**(mdl['gam'][chan[k]]-1) for k in range(45)], 1)     # local gamma slope (ngrid,45)
        sn2_t = 16.0*(mdl['n0']**2 + mdl['n1']**2*(0.5 + 0.25*xk))                                               # (ngrid,45)
        vn_t = np.einsum('ok,tok->to', q**2, sn2_t[:,None,:]*(gp[:,None,:]/lin['abar'][None,:,:])**2)           # (ngrid,32)
        qs = gdist.ppf((np.arange(60)+0.5)/60, k_gsm, scale=1.0/k_gsm)
        Rn = np.zeros_like(T)
        for s2 in qs:
            Rn += Psi(mu_t, s2*vs_c[None,:] + vn_t) - Psi(mu_t, s2*vs_c[None,:] + v_n[None,:])
        Rn /= len(qs)
        T = T + Rn
    F = sd[None,:]*norm.pdf(r) + mu_t*norm.cdf(r)
    V = (mu_t**2 + sd[None,:]**2)*norm.cdf(r) + mu_t*sd[None,:]*norm.pdf(r) - F**2
    Fm = (pt[:,None]*F).sum(0); Tm = (pt[:,None]*T).sum(0)
    Fc = F - Fm[None,:]; Tc_ = T - Tm[None,:]
    CF = (Fc*pt[:,None]).T @ Fc + ridge*np.diag((pt[:,None]*V).sum(0))
    A = np.linalg.solve(CF, (Fc*pt[:,None]).T @ Tc_).T
    a0 = Tm - A @ Fm
    resid = Tc_ - Fc @ A.T
    r2 = 1 - (pt[:,None]*resid**2).sum(0)/np.maximum((pt[:,None]*Tc_**2).sum(0), 1e-12)
    return dict(A=A, a0=a0, r2=r2, Trms=np.sqrt((pt[:,None]*T**2).sum(0)), t=t, T=T)
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
src = out(1); top = src.argmax(1)
for nm, i in [('Tc', 11), ('TcR', 25), ('TcRC', 28)]:
    o = out(i); d = o - src
    print("%-5s agree %2d/16 rmsCentred %.3f  per-image %s" % (nm, (o.argmax(1)==top).sum(), np.sqrt((cen(d)**2).mean()), np.sqrt((cen(d)**2).mean(1))))
mdl = L.model(W); lin = L.linearise5(W, mdl)
q, vR = L.q_modes_unit(W, mdl, 2.0, lin['sR'])
d = L.finish2(W, mdl, q, lin, vE=vR, delta_k=1.0)
sig_z = d['sig_z']
for tag, nt in [('F1', False), ('F2', True)]:
    tc = L.tone_comp2(W, mdl, lin, q, d['delta'], noise_term=nt)
    V2, b2 = L.apply_comp(W, tc['A'], tc['a0'])
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=d['w'], conv1_b=d['b'], conv2_w=V2, conv2_b=b2)
    print(tag, "target rms/sig_z", tc['Trms']/sig_z); print(tag, "R2", tc['r2']); print(tag, "max|A| %.3f, conv2 rel change %.4f, a0 %s" % (np.abs(tc['A']).max(), np.linalg.norm(V2-np.asarray(W['conv2_w']))/np.linalg.norm(np.asarray(W['conv2_w'])), tc['a0']))
    if nt:
        i = [0, 100, 200, 300, 400]
        print("   T(t) incl. noise term at t=", tc['t'][i]); 
        for o in (0, 25, 5, 1, 12): print("    unit %2d %s" % (o, tc['T'][i,o]))
