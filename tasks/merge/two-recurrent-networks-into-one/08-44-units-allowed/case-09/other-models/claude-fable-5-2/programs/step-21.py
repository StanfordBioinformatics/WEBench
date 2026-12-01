# WHY: package the weights+input-law objective into a module; continue L-BFGS from the saved point and from a second, structured initialisation (13 input-driven states + 1 start-up state); objective uses no candidate/behaviour data
import numpy as np, sys, time
code = r'''
import numpy as np, scipy.linalg as sl, scipy.optimize as so, time, sys
sys.path.insert(0, '/work'); import builder as B_
def setup(wrow, k, Tlen=256.):
    J16 = np.load('/work/joint16.npz'); F, G, C = J16['Fr'], J16['Gr'], J16['Cr']; Gx = G[:, :8]; g0 = G[:, 8]; n = 16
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
    Sig = B_.colored_cov(F, Gx, groups); Lst = sl.solve_discrete_lyapunov(F, np.outer(sstar, sstar)); S11 = Sig + Lst/Tlen; const = np.trace(Mw@S11)
    rho_p = groups[2][1]
    def phiR(Bp, Bm_):
        I = np.eye(Bm_.shape[0]); inv = np.linalg.inv(I-Bm_); B9 = Bp[3]@Bm_; B41 = Bp[5]@B9
        f = (28*I - 29*Bm_ + (B9@(I-B41)@inv)/41.)@inv@inv/28.
        return [f-I, None, rho_p[1]*Bm_ + rho_p[2]*(Bm_@Bm_)]
    def moments(Fr, Gr, qs, split=False):
        Bp = [Fr]
        for j in range(11): Bp.append(Bp[-1]@Bp[-1])
        X = np.concatenate([GE@Gr.T, np.outer(sstar, qs)[None]]); Y = np.concatenate([np.stack([Gr@E@Gr.T for E in Es]), np.outer(qs, qs)[None]])
        for j in range(12):
            BT = Bp[j].T; X = X + Fp[j]@X@BT; Y = Y + Bp[j]@Y@BT
        Phi = phiR(Bp, Fr); S12 = 0*X[3]; S22 = 0*Y[3]
        for g in range(3):
            S12 = S12 + rho0[g]*X[g]; S22 = S22 + rho0[g]*Y[g]
            if Phi[g] is not None:
                S12 = S12 + PhiF[g]@X[g] + X[g]@Phi[g].T; T = Phi[g]@Y[g]; S22 = S22 + T + T.T
        if split: return S12, S22, X[3], Y[3]
        return S12 + X[3]/Tlen, S22 + Y[3]/Tlen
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
    def whiten(Fr0, Gr0, qs0):
        S12, S22 = moments(Fr0, Gr0, qs0); w_, U_ = np.linalg.eigh(S22); Mwh = (U_/np.sqrt(w_))@U_.T; Mwi = np.linalg.inv(Mwh)
        return np.concatenate([(Mwh@Fr0@Mwi).ravel(), (Mwh@Gr0).ravel(), Mwh@qs0])
    def run(th0, tmax, label=''):
        t0 = time.time(); f0, _ = fun(th0); best = {'x': th0.copy(), 'f': f0}; it = [0]
        def fun_tr(th):
            f, g = fun(th)
            if f < best['f']: best['f'] = f; best['x'] = th.copy()
            return f, g
        def cb(xk):
            it[0] += 1
            if it[0] % 100 == 0: print('  %s it %d J %.6e t %.0fs' % (label, it[0], best['f'], time.time()-t0), flush=True)
            if time.time()-t0 > tmax: raise StopIteration
        try:
            res = so.minimize(fun_tr, th0, jac=True, method='L-BFGS-B', callback=cb, options=dict(maxiter=5000, maxfun=10000, ftol=1e-14, gtol=1e-11, maxcor=30))
            print('  ', label, res.message, res.nit)
        except StopIteration:
            print('  ', label, 'time-boxed stop after', it[0], 'iterations')
        print('  %s J %.6e -> %.6e' % (label, f0, best['f']))
        return best['x'], best['f']
    def finalize(th):
        Fr, Gr, qs = unpack(th); S12, S22 = moments(Fr, Gr, qs); Cr = C@S12@np.linalg.inv(S22)
        return dict(Fr=Fr, Grx=Gr, qstar=qs, Cr=Cr, gr=(np.eye(k)-Fr)@qs, d=C@sstar-Cr@qs)
    def rowerr(R):
        """per-row error variances: stationary part and transient part (averaged over Tlen)"""
        S12, S22, Xt, Yt = moments(R['Fr'], R['Grx'], R['qstar'], split=True); Cr = R['Cr']
        st = np.einsum('ij,jk,ik->i', C, Sig, C) - 2*np.einsum('ij,jk,ik->i', C, S12, Cr) + np.einsum('ij,jk,ik->i', Cr, S22, Cr)
        tr = (np.einsum('ij,jk,ik->i', C, Lst, C) - 2*np.einsum('ij,jk,ik->i', C, Xt, Cr) + np.einsum('ij,jk,ik->i', Cr, Yt, Cr))/Tlen
        return st, tr
    return dict(F=F, Gx=Gx, C=C, sstar=sstar, Sig=Sig, Lst=Lst, S11=S11, Mw=Mw, const=const, moments=moments, unpack=unpack, Jc=Jc, fun=fun, whiten=whiten, run=run, finalize=finalize, rowerr=rowerr, groups=groups)
'''
open('/work/jopt.py', 'w').write(code)
sys.path.insert(0, '/work'); import jopt, builder as B_, scipy.linalg as sl
wrow = np.load('/work/wrow_infl.npy'); k = 14
O = jopt.setup(wrow, k)
sv = np.load('/work/opt_infl.npz')
print('check saved J', O['Jc'](sv['theta']), sv['f'])
thA, fA = O['run'](sv['theta'], 110, 'contA')
np.savez('/work/opt_infl_A.npz', theta=thA, f=fA)
# structured init B: 13 input-driven states (weighted BT on the input-law covariance only) + 1 start-up state with pole 0.8
F, Gx, C, sstar = O['F'], O['Gx'], O['C'], O['sstar']
Q = sl.solve_discrete_lyapunov(F.T, O['Mw']); Ti, T, _ = B_.bt(O['Sig'], Q, 13)
Fr0 = sl.block_diag(Ti@F@T, [[0.8]]); Gr0 = np.vstack([Ti@Gx, np.zeros((1, 8))]); qs0 = np.r_[Ti@sstar, 1.0]
thB0 = O['whiten'](Fr0, Gr0, qs0)
thB, fB = O['run'](thB0, 170, 'structB')
np.savez('/work/opt_infl_B.npz', theta=thB, f=fB)
