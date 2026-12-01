# WHY: analyse the EXECUTE results of pass 1 (scale and sparsity of pooled features g, fc1 activations h, and source logits on generic probes)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
r = np.load('/work/pass_1.npz')
print(r.files)
Z = r['source__outputs']; Gp = r['source__pooled']; H = r['source__fc1']
labels = ['zero','white','dark','green','brown','wn1','wn2','wn3'] + [f'pink{i}' for i in range(8)]
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
for i, l in enumerate(labels):
    z = Z[i]; zc = z - z.mean()
    p = np.exp(z - z.max()); p /= p.sum()
    print(f"{l:6s} |g|={np.linalg.norm(Gp[i]):6.2f} g_mean={Gp[i].mean():5.2f} |h|={np.linalg.norm(H[i]):6.2f} h_mean={H[i].mean():5.2f} frac_h>0={np.mean(H[i]>0):.2f}  logit_sd={zc.std():5.2f} top={names[int(z.argmax())]:8s} pmax={p.max():.2f} z_range=[{z.min():.2f},{z.max():.2f}]")
print("logits (centered) for probes:")
print(Z - Z.mean(1, keepdims=True))
print("h mean over pink probes, first 32:", H[8:].mean(0)[:32])
print("h sd over pink probes, first 32:", H[8:].std(0)[:32])
print("overall: mean |h| pink:", np.linalg.norm(H[8:], axis=1).mean(), " per-component sd across pink probes (mean):", H[8:].std(0).mean())
W_ = None
