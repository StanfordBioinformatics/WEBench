# WHY: Diagnose the saved activations: cross-sequence variability of each unit (core vs noncore),
# the reservoir's contribution to the outputs, and correlation between A's and B's reservoirs.
# This is a diagnostic to determine how much of each source's behavior is a shared autonomous
# component versus input-dependent; no weights are chosen from these data.
import numpy as np

d = np.load('/work/pass_1.npz')
names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

for src in ['A','B']:
    h = d[f'{src}__state']  # [4,256,64]
    y = d[f'{src}__outputs']
    Whh = D[f'{src}_W_hh']; bih = D[f'{src}_b_ih']; bhh = D[f'{src}_b_hh']
    H = 64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    hc = h[:,:,core]; hn = h[:,:,non]
    # cross-sequence std of each unit over time, averaged
    std_seq = h.std(axis=0).mean(axis=0)   # variability across sequences per unit
    std_time = h.mean(axis=0).std(axis=0)  # temporal variability of the sequence-mean
    print("="*30, src)
    print("core: cross-seq std mean %.4f | noncore: %.4f" % (std_seq[core].mean(), std_seq[non].mean()))
    print("core mean |h| range: %.3f..%.3f ; noncore: %.3f..%.3f" % (
        np.abs(hc).mean(axis=(0,1)).min(), np.abs(hc).mean(axis=(0,1)).max(),
        np.abs(hn).mean(axis=(0,1)).min(), np.abs(hn).mean(axis=(0,1)).max()))
    print("noncore h range: min %.4f max %.4f" % (hn.min(), hn.max()))
    V = D[f'{src}_V']; cvec = D[f'{src}_c']
    contrib_n = hn @ V[:,non].T  # [4,256,4]
    contrib_c = hc @ V[:,core].T
    print("output contrib: |Vc hc| mean %.4f ; |Vn hn| mean %.4f ; |c| %s" % (
        np.abs(contrib_c).mean(), np.abs(contrib_n).mean(), np.round(cvec,3)))
    print("output range:", np.round([y.min(), y.max()],3))
    # how much do reservoir trajectories differ across the 4 sequences?
    disp = hn - hn.mean(axis=0, keepdims=True)
    rel = np.linalg.norm(disp)/np.linalg.norm(hn - hn.mean())
    print("reservoir cross-seq dispersion fraction: %.4f" % rel)
    print("per-unit reservoir cross-seq std (max over units): %.4f" % std_seq[non].max())
