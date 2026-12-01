# WHY: summarise EXECUTE results of passes 2-11 (160 synthetic images): logit scale, argmax distribution, measured correlation of partner logits vs the cosine of their fc2 rows, and structure of fc1 activations
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
names = ["Abys","Beng","Birm","Bomb","EMau","MCoon","Pers","Ragd","RBlue","Siam","Beag","Cock","Sett","GSP","GPyr","Hava","MinP","Pug","Samo","York"]
red = np.asarray(W["redirect"]).astype(int)
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64)
Wc = fc2_w - fc2_w.mean(0); G = Wc@Wc.T
dg = np.sqrt(np.diag(G)); Cos = G/np.outer(dg,dg)
L = []; H = []
for p in range(2, 12):
    z = np.load(f"/work/pass_{p}.npz"); L.append(z["source__outputs"]); H.append(z["source__fc1"])
L = np.concatenate(L); H = np.concatenate(H)
np.save("/work/L_all.npy", L); np.save("/work/H_all.npy", H)
n = len(L); print("n images", n)
Lc = L - L.mean(1, keepdims=True)
print("argmax counts:", {names[k]: int((L.argmax(1)==k).sum()) for k in range(20)})
print("mean centred logit per unit:", Lc.mean(0))
print("sd centred logit per unit  :", Lc.std(0))
print("per-image sd across units: median", np.median(L.std(1)), "quantiles", np.quantile(L.std(1), [0.1,0.25,0.5,0.75,0.9,1.0]))
print("fc1 L2 norm quantiles", np.quantile(np.linalg.norm(H,axis=1), [0,0.1,0.5,0.9,1.0]))
C = np.cov(Lc.T)
d = np.sqrt(np.diag(C)); R = C/np.outer(d,d)
print("measured logit correlation (x100):"); print(np.round(R*100).astype(int))
print("pair: row-cos  measured-corr  regression coef t<-s, s<-t")
for s,t in red:
    print(f"  {names[s]:>5s}->{names[t]:<5s} cos={Cos[s,t]:+.2f}  corr={R[s,t]:+.2f}   C_st/C_ss={C[s,t]/C[s,s]:+.2f}  C_st/C_tt={C[s,t]/C[t,t]:+.2f}   sd_s={d[s]:.2f} sd_t={d[t]:.2f}")
iu = np.triu_indices(20,1)
print("corr between row-cos and measured logit-corr over all pairs:", np.corrcoef(Cos[iu], R[iu])[0,1])
# model-form check: is measured C close to a*G + b*G^2 ?
A = np.stack([G[iu], (G@G)[iu]],1)
A2 = np.concatenate([A, np.stack([np.diag(G), np.diag(G@G)],1)])
y = np.concatenate([C[iu], np.diag(C)])
coef, res, rk, sv = np.linalg.lstsq(A2, y, rcond=None)
pred = A2@coef
print("descriptive: C ~ a*G + b*G^2 with a,b =", coef, " R^2 =", 1-((y-pred)**2).sum()/((y-y.mean())**2).sum())
ev = np.linalg.eigvalsh(C)[::-1]; print("eigenvalues of measured logit covariance:", ev)
# fc1 structure
Hm = H.mean(0); print("fc1 mean activation: mean", Hm.mean(), " frac units with mean<0.01:", (Hm<0.01).mean())
Hc = H - Hm; evh = np.linalg.eigvalsh(np.cov(Hc.T))[::-1]
print("fc1 covariance top eigenvalues:", evh[:12], " trace", evh.sum(), " participation ratio", evh.sum()**2/(evh**2).sum())
