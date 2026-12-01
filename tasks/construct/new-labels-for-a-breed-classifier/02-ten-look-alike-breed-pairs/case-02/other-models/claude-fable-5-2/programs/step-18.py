# WHY: analyse already-returned EXECUTE results (passes 1-6): per-breed mean/sd of source logits and per-class mean/sd of candidate scores over the 40 balanced drawings, against the weights-only quantities g_u (centred row norm^2) and ||w_a-w_b||^2, to check the model's qualitative picture on the real network
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ['Abyssinian','Bengal','Birman','Bombay','Ragdoll','RussianBlue','AmBulldog','AmPitBull','Boxer','EngCocker','EngSetter','Havanese','Keeshond','Leonberger','MinPinscher','Newfoundland','Pug','Samoyed','StaffBull','Yorkshire']
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
fc2 = np.asarray(W['fc2_w'], dtype=np.float64)
Wt = fc2 - fc2.mean(0, keepdims=True); g = (Wt**2).sum(1)
zs = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(2,7)])
za = np.concatenate([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in range(2,7)])
zc = zs - zs.mean(1, keepdims=True)                 # remove per-input common mode
mu = zc.mean(0); sd = zc.std(0)
print('breed: g_u, mean centred logit over 40 drawings, sd')
for u in np.argsort(-g): print(f'  {names[u]:12s} g={g[u]:.2f} mean={mu[u]:+.2f} sd={sd[u]:.2f}')
print('corr(g, mean centred logit) =', np.corrcoef(g, mu)[0,1], ' corr(sqrt(g), sd) =', np.corrcoef(np.sqrt(g), sd)[0,1])
print('sd / sqrt(g) (feature-scale estimate on drawings):', sd/np.sqrt(g), 'mean', (sd/np.sqrt(g)).mean())
zac = za - za.mean(1, keepdims=True)
dn = np.array([np.sum((fc2[a]-fc2[b])**2) for a,b in pairs])
print('class: mean candidate score, sd, ||w_a-w_b||^2')
for c,(a,b) in enumerate(pairs): print(f'  class {c} {names[a]}/{names[b]}: mean {zac[:,c].mean():+.2f} sd {zac[:,c].std():.2f}  dn {dn[c]:.2f}')
r1 = np.load('/work/pass_1.npz')['source__outputs']
print('grey-image class scores (pair means):', np.array([(r1[0,a]+r1[0,b])/2 for a,b in pairs]))
