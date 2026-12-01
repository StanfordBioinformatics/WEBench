# WHY: verify from EXECUTE results (pass 12) that the final candidate's logits equal the stated per-pair mix of the source's returned logits, that dead units are at -1e5, and that only target units are predicted
import numpy as np
names = ["Abys","Beng","Birm","Bomb","EMau","MCoon","Pers","Ragd","RBlue","Siam","Beag","Cock","Sett","GSP","GPyr","Hava","MinP","Pug","Samo","York"]
z = np.load("/work/pass_12.npz"); so = z["source__outputs"]; ao = z["answer__outputs"]
red = np.asarray(W["redirect"]).astype(int)
alpha = np.load("/work/alpha_final.npy")
err = 0.0
for (s,t), a in zip(red, alpha):
    err = max(err, np.abs((1-a)*so[:,t] + a*so[:,s] - ao[:,t]).max())
print("alphas (redirect order):", alpha)
print("max |candidate target logit - mix of source logits| =", err)
print("dead-unit logits:", np.unique(ao[:, red[:,0]]))
print("candidate predictions:", [names[i] for i in ao.argmax(1)], " all in target set:", set(ao.argmax(1)) <= set(red[:,1].tolist()))
print("source predictions   :", [names[i] for i in so.argmax(1)])
f = np.load("/work/answer.npz")
print("file:", f["new_fc2_w"].shape, f["new_fc2_b"].shape, f["new_fc2_w"].dtype, "max|w|", np.abs(f["new_fc2_w"]).max(), "max|b|", np.abs(f["new_fc2_b"]).max())
