# WHY: (1) importance weights via first-order influence recursion (measured source sensitivities from pass 1 + recurrent weights); (2) minimise a weights+input-law objective J (weighted stationary + start-up transient readout error) over 14-state filters with L-BFGS (complex-step gradients). No candidate/behaviour data enters J.
import numpy as np, scipy.linalg as sl, scipy.optimize as so, time, sys
sys.path.insert(0, '/work'); import builder as B_
np.set_printoptions(precision=4, suppress=True, linewidth=250)
t00 = time.time(); H = 64
D = np.load('/work/pass_1.npz'); S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
kappa = 2.0; wfloor = 0.005; wrows = []
for p in 'AB':
    y = D[p+'__outputs']; h = D[p+'__state']; z = D[p+'__update_gate']; r = D[p+'__reset_gate']; n_ = D[p+'__new_gate']
    N = S[p]['N']; V = W[p+'_V']; Whh = W[p+'_W_hh']; bhh = W[p+'_b_hh']; m = len(N)
    hprev = np.concatenate([np.zeros_like(h[:, :1]), h[:, :-1]], axis=1)
    zz = z[:, :, N].reshape(-1, m); rr = r[:, :, N].reshape(-1, m); nn = n_[:, :, N].reshape(-1, m); hp = hprev[:, :, N].reshape(-1, m)
    inner = (hprev@Whh[2*H:][N].T + bhh[2*H+N]).reshape(-1, m)
    a_n = np.sqrt((((1-nn**2)*rr)**2).mean(0)); a_r = np.sqrt((((1-nn**2)*inner*rr*(1-rr))**2).mean(0))
    a_z = np.sqrt(((zz*(1-zz)*(hp-nn))**2).mean(0))/np.sqrt(1-zz.mean(0)**2)
    Bm = (a_r**2)[:, None]*Whh[:H][np.ix_(N, N)]**2 + (a_z**2)[:, None]*Whh[H:2*H][np.ix_(N, N)]**2 + (a_n**2)[:, None]*Whh[2*H:][np.ix_(N, N)]**2
    np.fill_diagonal(Bm, 0.0)
    v = np.linalg.norm(V[:, N], axis=0)**2
    infl = np.linalg.solve(np.eye(m)-Bm.T, v)
    print(p, 'spectral radius of squared-gain matrix %.3f' % np.abs(np.linalg.eigvals(Bm)).max()); print('  |V_i|^2', v); print('  influence I_i', infl)
    Dp = y.reshape(-1, 4).var(0).sum()
    wg = np.maximum(kappa*np.vstack([a_r, a_z, a_n])**2*infl/Dp, wfloor)
    wrows += [wg.reshape(-1), np.ones(4)/Dp]
wrow = np.concatenate(wrows); np.save('/work/wrow_infl.npy', wrow)
J16 = np.load('/work/joint16.npz'); F, G, C = J16['Fr'], J16['Gr'], J16['Cr']; Gx = G[:, :8]; g0 = G[:, 8]; n = 16; k = 14
groups = B_.input_groups(); sstar = np.linalg.solve(np.eye(n)-F, g0)
Mw = C.T@(wrow[:, None]*C)
Fp = [F]
for j in range(11): Fp.append(Fp[-1]@Fp[-1])
Es = [g[0] for g in groups]; rho0 = [g[1][0] for g in groups]; GE = np.stack([Gx@E for E in Es])
PhiF = []
for E, rho in groups:
    P = np.zeros((n, n)); Fk = np.eye(n)
    for kk in range(1, len(rho)):
        Fk = Fk@F; P += rho[kk]*Fk
    PhiF.append(P)
Sig = B_.colored_cov(F, Gx, groups); Lst = sl.solve_discrete_lyapunov(F, np.outer(sstar, sstar)); S11 = Sig + Lst/256.; const = np.trace(Mw@S11)
rho_p = groups[2][1]
def phiR(Bp, Bm_):
    I = np.eye(Bm_.shape[0]); inv = np.linalg.inv(I-Bm_); B9 = Bp[3]@Bm_; B41 = Bp[5]@B9
    f = (28*I - 29*Bm_ + (B9@(I-B41)@inv)/41.)@inv@inv/28.
    return [f-I, None, rho_p[1]*Bm_ + rho_p[2]*(Bm_@Bm_)]
print('closed-form Phi check', np.abs(phiR(Fp, F)[0]-PhiF[0]).max(), np.abs(phiR(Fp, F)[2]-PhiF[2]).max())
def moments(Fr, Gr, qs):
    Bp = [Fr]
    for j in range(11): Bp.append(Bp[-1]@Bp[-1])
    X = np.concatenate([GE@Gr.T, np.outer(sstar, qs)[None]]); Y = np.concatenate([np.stack([Gr@E@Gr.T for E in Es]), np.outer(qs, qs)[None]])
    for j in range(12):
        BT = Bp[j].T; X = X + Fp[j]@X@BT; Y = Y + Bp[j]@Y@BT
    Phi = phiR(Bp, Fr); S12 = X[3]/256.; S22 = Y[3]/256.
    for g in range(3):
        S12 = S12 + rho0[g]*X[g]; S22 = S22 + rho0[g]*Y[g]
        if Phi[g] is not None:
            S12 = S12 + PhiF[g]@X[g] + X[g]@Phi[g].T; T = Phi[g]@Y[g]; S22 = S22 + T + T.T
    return S12, S22
def unpack(th): return th[:k*k].reshape(k, k), th[k*k:k*k+8*k].reshape(k, 8), th[k*k+8*k:]
def Jc(th):
    Fr, Gr, qs = unpack(th); S12, S22 = moments(Fr, Gr, qs)
    return const - np.trace(Mw@S12@np.linalg.solve(S22, S12.T))
def fun(th):
    Fr = unpack(th)[0]
    if np.abs(np.linalg.eigvals(Fr)).max() > 0.9995: return 1e3, np.zeros_like(th)
    val = Jc(th); g = np.zeros_like(th); thc = th.astype(complex)
    for j in range(len(th)):
        thc[j] += 1e-30j; g[j] = Jc(thc).imag/1e-30; thc[j] = th[j]
    return float(np.real(val)), g
# initialisation: weighted BT on (S11, weighted observability Gramian), transient-optimal offset, whitened coordinates
Q = sl.solve_discrete_lyapunov(F.T, Mw); Ti, T, sv = B_.bt(S11, Q, k)
Fr0 = Ti@F@T; Gr0 = Ti@Gx; qs0 = Ti@sstar
S12, S22 = moments(Fr0, Gr0, qs0); w_, U_ = np.linalg.eigh(S22); Mwh = (U_/np.sqrt(w_))@U_.T; Mwi = np.linalg.inv(Mwh)
th0 = np.concatenate([(Mwh@Fr0@Mwi).ravel(), (Mwh@Gr0).ravel(), Mwh@qs0])
# cross-check J against the independent error-system computation
Cr0 = C@S12@np.linalg.inv(S22); Fe = sl.block_diag(F, Fr0); Ce = np.hstack([C, -Cr0])
Se = B_.colored_cov(Fe, np.vstack([Gx, Gr0]), groups); v_ = np.r_[sstar, qs0]; Se = Se + sl.solve_discrete_lyapunov(Fe, np.outer(v_, v_))/256.
print('J init (moments) %.6e  vs error-system %.6e ; const %.4e' % (Jc(th0), np.trace((wrow[:, None]*Ce)@Se@Ce.T), const))
t0 = time.time(); f0, g0_ = fun(th0); print('one fun+grad: %.2f s' % (time.time()-t0), ' J0 = %.6e |g| = %.3e' % (f0, np.linalg.norm(g0_)))
hist = []
def cb(xk):
    hist.append(1)
    if time.time()-t00 > 150: raise StopIteration
best = {'x': th0, 'f': f0}
def fun_tr(th):
    f, g = fun(th)
    if f < best['f']: best['f'] = f; best['x'] = th.copy()
    return f, g
try:
    res = so.minimize(fun_tr, th0, jac=True, method='L-BFGS-B', callback=cb, options=dict(maxiter=2000, maxfun=4000, ftol=1e-13, gtol=1e-10))
    print(res.message, res.nit)
except StopIteration:
    print('time-boxed stop after', len(hist), 'iterations')
print('J: init %.6e -> best %.6e ; sqrt(J) %.5f -> %.5f ; elapsed %.1f s' % (f0, best['f'], np.sqrt(f0), np.sqrt(best['f']), time.time()-t00))
np.savez('/work/opt_infl.npz', theta=best['x'], f=best['f'], theta0=th0, f0=f0, wrow=wrow)
