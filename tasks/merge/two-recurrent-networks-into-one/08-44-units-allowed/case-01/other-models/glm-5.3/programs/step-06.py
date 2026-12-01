# WHY: The noncore 48-unit subsystem is autonomous (doesn't read core). To compress 128 source
# units into 44, the noncore subsystem must be compressible or shared between A and B. I check:
# (a) whether A and B share the same noncore subsystem (identical weights up to permutation),
# (b) rank/spectral structure of the noncore recurrent block W_hn^{nn},
# (c) ranks of the matrices that READ h^non (core gates, core candidates, V),
# (d) repeated rows/columns, symmetry, integer structure.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

def parts(src):
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    return dict(core=core, non=non,
        Win_n=Wih[2*H:][non], Wrn=Whh[:H][np.ix_(core,non)], Wzn=Whh[H:2*H][np.ix_(core,non)],
        Wnn=Whh[2*H:][np.ix_(non,non)], Wcn=Whh[2*H:][np.ix_(core,non)],
        Vn=D[f'{src}_V'][:,non], b_in_n=bih[2*H:][non], b_hn_n=bhh[2*H:][non],
        zc=bih[H:2*H][non]+bhh[H:2*H][non], rc=bih[:H][non]+bhh[:H][non],
        Win_c=Wih[2*H:][core], Wrr=Whh[:H][np.ix_(core,core)], Wcc=Whh[2*H:][np.ix_(core,core)],
        Vc=D[f'{src}_V'][:,core], zc_c=bih[H:2*H][core]+bhh[H:2*H][core])

PA, PB = parts('A'), parts('B')
for nm, M in [("A Wnn",PA['Wnn']),("B Wnn",PB['Wnn'])]:
    sv = np.linalg.svd(M, compute_uv=False)
    print(nm, "svals:", np.round(sv,3))
    ev = np.linalg.eigvals(M)
    print(nm, "eig |.| sorted:", np.round(np.sort(np.abs(ev))[::-1],3))
    print(nm, "symmetric?", np.allclose(M, M.T), " normal?", np.allclose(M@M.T, M.T@M))
print()
print("A noncore const z (sig):", np.round(1/(1+np.exp(-PA['zc'])),3).tolist())
print("B noncore const z (sig):", np.round(1/(1+np.exp(-PB['zc'])),3).tolist())
print("A noncore const r (sig):", np.round(1/(1+np.exp(-PA['rc'])),3).tolist())
print("B noncore const r (sig):", np.round(1/(1+np.exp(-PB['rc'])),3).tolist())
# Do A and B share noncore subsystem? compare sorted singular values and sorted entries
print("\nA Wnn sorted entries vs B:", np.allclose(np.sort(PA['Wnn'].ravel()), np.sort(PB['Wnn'].ravel())))
print("A Win_n sorted vs B:", np.allclose(np.sort(PA['Win_n'].ravel()), np.sort(PB['Win_n'].ravel())))
print("A Vn shape", PA['Vn'].shape, "B Vn", PB['Vn'].shape)
# ranks of readers of h^non
for src, P in [('A',PA),('B',PB)]:
    R = np.vstack([P['Wrn'], P['Wzn'], P['Wcn'], P['Vn']])
    print(src, "reader stack rank:", np.linalg.matrix_rank(R))
    for k,nm in [(P['Wrn'],'Wrn'),(P['Wzn'],'Wzn'),(P['Wcn'],'Wcn'),(P['Vn'],'Vn')]:
        print("  ", nm, "rank", np.linalg.matrix_rank(k), "shape", k.shape)
    print("  Win_n rank", np.linalg.matrix_rank(P['Win_n']))
    print("  Wnn rank", np.linalg.matrix_rank(P['Wnn']))
