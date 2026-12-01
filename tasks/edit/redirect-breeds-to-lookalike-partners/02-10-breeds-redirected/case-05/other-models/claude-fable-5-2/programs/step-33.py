# WHY: analysis of the final EXECUTE verification (pass 12): the candidate logits must equal the designed mix of the returned source logits plus the per-pair bias term, redirected units must sit exactly 1000 below their targets, and only target units may be predicted
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
r = np.load('/work/pass_12.npz'); zs = r['source__outputs']; za = r['answer__outputs']
red = np.asarray(W['redirect']).astype(int); terms = np.load('/work/final_terms.npy'); alpha = 0.55
ok = True
for k, (s, t) in enumerate(red):
    resid = za[:, t] - (alpha * zs[:, t] + (1 - alpha) * zs[:, s]); gap = za[:, t] - za[:, s]
    good = np.allclose(resid, terms[k], atol=1e-9) and np.allclose(gap, 1000.0, atol=1e-9)
    ok &= good
    print(f"{names[s]:8s}->{names[t]:8s}: residual={resid.mean():.4f} (designed {terms[k]:.4f}, spread {np.ptp(resid):.1e}); target-minus-redirected logit in [{gap.min():.6f}, {gap.max():.6f}]  {'OK' if good else 'MISMATCH'}")
pred = za.argmax(1); mp = np.arange(20); mp[red[:, 0]] = red[:, 1]
print("all relations hold:", ok, "| predictions only on target units:", set(pred.tolist()) <= set(red[:, 1].tolist()))
print("source top-1 (pair-mapped):", [names[i] for i in mp[zs.argmax(1)]])
print("candidate top-1:           ", [names[i] for i in pred])
a = np.load('/work/answer.npz')
print("file:", {k: (a[k].shape, str(a[k].dtype)) for k in a.files}, "| rows of redirected units equal their target rows:", all(np.array_equal(a['new_fc2_w'][s], a['new_fc2_w'][t]) for s, t in red))
