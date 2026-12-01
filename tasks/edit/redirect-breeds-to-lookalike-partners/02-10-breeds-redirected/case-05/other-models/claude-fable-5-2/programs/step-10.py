# WHY: analyse pass 2 (EXECUTE results only): check the returned candidate logits against the designed relation to the returned source logits, and that redirected units never win
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
r = np.load('/work/pass_2.npz'); print(r.files)
zs = r['source__outputs']; za = r['answer__outputs']
print("fc1 identical between source and candidate runs:", np.abs(r['source__fc1'] - r['answer__fc1']).max())
red = np.asarray(W['redirect']).astype(int)
ans = np.load('/work/answer.npz'); nb = ans['new_fc2_b']
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
alpha = 0.55
for s, t in red:
    resid = za[:, t] - (alpha * zs[:, t] + (1 - alpha) * zs[:, s])      # should be one constant per pair (the bias term)
    gap = za[:, t] - za[:, s]                                           # should be exactly 1000
    print(f"{names[s]:8s}->{names[t]:8s}: residual mean={resid.mean():.4f} spread={np.ptp(resid):.2e}   target-minus-source logit: min={gap.min():.3f} max={gap.max():.3f}")
pred_c = za.argmax(1); pred_s = zs.argmax(1)
mp = np.arange(20); mp[red[:, 0]] = red[:, 1]
print("source top-1:", [names[i] for i in pred_s])
print("source top-1 mapped by redirect:", [names[i] for i in mp[pred_s]])
print("candidate top-1:", [names[i] for i in pred_c])
print("candidate predicts only target units:", set(pred_c.tolist()) <= set(red[:, 1].tolist()))
