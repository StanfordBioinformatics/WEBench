# WHY: weights-only analysis of the block structure; build the linear (small-signal) subsystem of each source and compute its minimal order (Hankel singular values), alone and jointly
import numpy as np, scipy.linalg as sl
np.set_printoptions(precision=4, suppress=True, linewidth=220)
H = 64
def sig(u): return 0.5*(1+np.tanh(u/2))
sys = {}
for p in 'AB':
    Wih = W[p+'_W_ih']; Whh = W[p+'_W_hh']; bih = W[p+'_b_ih']; bhh = W[p+'_b_hh']; V = W[p+'_V']; c = W[p+'_c']
    rn = np.linalg.norm(Whh[:H], axis=1)
    N = np.where(rn > 0)[0]; L = np.where(rn == 0)[0]
    print('=====', p, 'N', N, len(N), 'L count', len(L))
    print('max |Wih r,z rows L|', np.abs(Wih[np.r_[L, H+L]]).max(), 'max |Whh r,z rows L|', np.abs(Whh[np.r_[L, H+L]]).max())
    Whr = Whh[:H]; Whz = Whh[H:2*H]; Whn = Whh[2*H:]; Win = Wih[2*H:]
    for gname, G in (('r', Whr), ('z', Whz), ('n', Whn)):
        for a, an in ((L, 'L'), (N, 'N')):
            for b, bn in ((L, 'L'), (N, 'N')):
                blk = G[np.ix_(a, b)]
                print('W_h%s[%s,%s] absmax %.4g rms %.4g' % (gname, an, bn, np.abs(blk).max(), np.sqrt((blk**2).mean())))
    print('Win[L] absmax %.4g, Win[N] absmax %.4g' % (np.abs(Win[L]).max(), np.abs(Win[N]).max()))
    print('V[:,L] rms %.4g  V[:,N] rms %.4g' % (np.sqrt((V[:, L]**2).mean()), np.sqrt((V[:, N]**2).mean())))
    z = sig(bih[H+L] + bhh[H+L]); r = sig(bih[L] + bhh[L])
    print('z const range', z.min(), z.max(), ' r const range', r.min(), r.max())
    F = np.diag(z) + ((1-z)*r)[:, None]*Whn[np.ix_(L, L)]
    Gx = (1-z)[:, None]*Win[L]
    Gh = ((1-z)*r)[:, None]*Whn[np.ix_(L, N)]
    g0 = (1-z)*(bih[2*H+L] + r*bhh[2*H+L])
    P = np.vstack([Whr[np.ix_(N, L)], Whz[np.ix_(N, L)], Whn[np.ix_(N, L)]])
    VL = V[:, L]
    ev = np.linalg.eigvals(F)
    print('eig F |.| sorted desc', np.sort(np.abs(ev))[::-1][:30])
    G = np.hstack([Gx, Gh, g0[:, None]]); C = np.vstack([P, VL])
    print('svd G', np.linalg.svd(G, compute_uv=False)[:24])
    print('svd C', np.linalg.svd(C, compute_uv=False)[:24])
    print('svd Gx', np.linalg.svd(Gx, compute_uv=False))
    print('svd Gh', np.linalg.svd(Gh, compute_uv=False))
    print('svd P', np.linalg.svd(P, compute_uv=False)[:20])
    print('svd VL', np.linalg.svd(VL, compute_uv=False))
    rho = np.abs(ev).max()
    if rho < 1:
        Wc = sl.solve_discrete_lyapunov(F, G@G.T); Wo = sl.solve_discrete_lyapunov(F.T, C.T@C)
        hsv = np.sqrt(np.abs(np.sort(-np.real(np.linalg.eigvals(Wc@Wo)))))
        print('Hankel SVs', hsv[:30])
        print('eig Wc', np.sort(np.linalg.eigvalsh(Wc))[::-1][:24])
        print('eig Wo', np.sort(np.linalg.eigvalsh(Wo))[::-1][:24])
    sys[p] = dict(N=N, L=L, F=F, Gx=Gx, Gh=Gh, g0=g0, P=P, VL=VL, z=z, r=r)
    np.savez('/work/lin_'+p+'.npz', N=N, L=L, F=F, Gx=Gx, Gh=Gh, g0=g0, P=P, VL=VL, z=z, r=r)
# joint system
FA, FB = sys['A']['F'], sys['B']['F']
nA, nB = FA.shape[0], FB.shape[0]
F = sl.block_diag(FA, FB)
GxJ = np.vstack([sys['A']['Gx'], sys['B']['Gx']])
GhJ = sl.block_diag(sys['A']['Gh'], sys['B']['Gh'])
g0J = np.r_[sys['A']['g0'], sys['B']['g0']][:, None]
G = np.hstack([GxJ, GhJ, g0J])
C = sl.block_diag(np.vstack([sys['A']['P'], sys['A']['VL']]), np.vstack([sys['B']['P'], sys['B']['VL']]))
if np.abs(np.linalg.eigvals(F)).max() < 1:
    Wc = sl.solve_discrete_lyapunov(F, G@G.T); Wo = sl.solve_discrete_lyapunov(F.T, C.T@C)
    hsv = np.sqrt(np.abs(np.sort(-np.real(np.linalg.eigvals(Wc@Wo)))))
    print('JOINT Hankel SVs', hsv[:40])
