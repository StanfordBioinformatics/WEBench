# WHY: analyse pass 1 (EXECUTE results only): scale of source logits and fc1 on synthetic images; check the candidate's outputs equal the stated mix of the source's returned logits and that dead units never win
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ["Abys","Beng","Birm","Bomb","EMau","MCoon","Pers","Ragd","RBlue","Siam","Beag","Cock","Sett","GSP","GPyr","Hava","MinP","Pug","Samo","York"]
z = np.load("/work/pass_1.npz")
print(z.files)
so = z["source__outputs"]; ao = z["answer__outputs"]; sh = z["source__fc1"]; ah = z["answer__fc1"]
red = np.asarray(W["redirect"]).astype(int)
print("source logits:"); print(so)
print("source argmax:", [names[i] for i in so.argmax(1)])
print("candidate logits (target units):"); print(ao[:, sorted(red[:,1])])
print("candidate dead-unit logits unique:", np.unique(ao[:, sorted(red[:,0])]))
print("candidate argmax:", [names[i] for i in ao.argmax(1)])
alpha = 0.45
mix = np.stack([(1-alpha)*so[:,t] + alpha*so[:,s] for s,t in red], 1)
got = np.stack([ao[:,t] for s,t in red], 1)
print("max |candidate - mix of source logits| =", np.abs(mix-got).max())
print("fc1 identical between source and candidate:", np.abs(sh-ah).max())
print("fc1 stats: mean", sh.mean(), "max", sh.max(), "frac zero", (sh==0).mean(), "per-image L2", np.linalg.norm(sh,axis=1))
print("logit sd across units per image:", so.std(1))
print("logit sd across images per unit:", so.std(0))
