# WHY: Analyze the 16 core units of each source: input vs recurrent weight magnitudes (are gates
# dominated by the reservoir readout, i.e. nearly input-independent or saturated?), duplicate or
# linearly dependent rows (redundant units), and PCA of the actual core states from pass_1 (effective
# dimensionality). Also test linear cross-predictability between A's and B's core states.
# These are weight computations plus diagnostics on EXECUTE-provided activations; no fitting of
# candidate weights happens here.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
d = np.load('/work/pass_1.npz')

for src in ['A','B']:
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    print("="*30, src)
    print("core idx:", core.tolist())
    # input row norms for core
    for bn, sl in [("r",slice(0,H)),("z",slice(H,2*H)),("n",slice(2*H,3*H))]:
        ri = np.linalg.norm(Wih[sl][core],axis=1)
        rc = np.linalg.norm(Whh[sl][:,core],axis=0)  # how core cols feed this block
        rn = np.linalg.norm(Whh[sl][:,non],axis=0)
        print(f"core {bn}: |W_i rows| min/med/max = {ri.min():.3f}/{np.median(ri):.3f}/{ri.max():.3f}; "
              f"|W_h(core cols)| med {np.median(rc):.1f}; |W_h(non cols)| med {np.median(rn):.1f}")
    # biases of core gates
    br = bih[:H][core]+bhh[:H][core]; bz = bih[H:2*H][core]+bhh[H:2*H][core]
    print("core gate biases r:", np.round(br,2).tolist())
    print("core gate biases z:", np.round(bz,2).tolist())
    # duplicate rows in core W_in? linear dependence of core rows of W_in
    Winc = Wih[2*H:][core]
    print("core W_in row norms:", np.round(np.linalg.norm(Winc,axis=1),3).tolist())
    # PCA of core states
    hc = d[f'{src}__state'][:,:,core].reshape(-1,16)
    U,s,Vt = np.linalg.svd(hc - hc.mean(0), full_matrices=False)
    print("core state PCA sv:", np.round(s,4).tolist())
    # correlations between core units
    C = np.corrcoef(hc.T)
    np.fill_diagonal(C, 0)
    print("max |corr| between core units:", np.abs(C).max())

hA = d['A__state'][:,:,np.where(np.linalg.norm(D['A_W_hh'][:64],axis=1)>0)[0]].reshape(-1,16)
hB = d['B__state'][:,:,np.where(np.linalg.norm(D['B_W_hh'][:64],axis=1)>0)[0]].reshape(-1,16)
# linear predictability A<->B core states
X = np.hstack([hB, np.ones((len(hB),1))])
coef,*_ = np.linalg.lstsq(X, hA, rcond=None)
print("lin Bcore->Acore rel err: %.4f" % (np.linalg.norm(X@coef-hA)/np.linalg.norm(hA-hA.mean(0))))
X2 = np.hstack([hA, np.ones((len(hA),1))])
coef2,*_ = np.linalg.lstsq(X2, hB, rcond=None)
print("lin Acore->Bcore rel err: %.4f" % (np.linalg.norm(X2@coef2-hB)/np.linalg.norm(hB-hB.mean(0))))
# also joint PCA of both cores
Hj = np.hstack([hA,hB])
U,s,Vt = np.linalg.svd(Hj-Hj.mean(0), full_matrices=False)
print("joint core PCA sv:", np.round(s,4).tolist())
