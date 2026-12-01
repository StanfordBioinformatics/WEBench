# WHY: Quantitatively analyze and compare our 4 new ablation candidates (E, F, G, H) against earlier candidates across Passes 6-21 on the 16-image suite.
import numpy as np

clean = np.load("/work/pass_6.npz")["source__outputs"]
models = [
    ("0. source (unmod)",        np.load("/work/pass_7.npz")["source__outputs"]),
    ("1. cand_pt (pointwise)",   np.load("/work/pass_8.npz")["cand_pt__outputs"]),
    ("12. gsm15_act2_vm (P0)",   np.load("/work/pass_13.npz")["cand_gsm_act2_vm__outputs"]),
    ("B. bal35_act1p0_b2",       np.load("/work/pass_15.npz")["cand_bal_act1_b2__outputs"]),
    ("C. bal35_act2_c2bal",      np.load("/work/pass_16.npz")["cand_bal_act2_c2bal__outputs"]),
    ("E. bal35_glob_b2 (noAct)", np.load("/work/pass_18.npz")["cand_bal35_glob_b2__outputs"]),
    ("F. bal35_act1bal_b2",      np.load("/work/pass_19.npz")["cand_bal35_act1bal_b2__outputs"]),
    ("G. bal35_act1bal_diag2",   np.load("/work/pass_20.npz")["cand_bal35_act1bal_diag2__outputs"]),
    ("H. bal35_act1bal_nob2",    np.load("/work/pass_21.npz")["cand_bal35_act1bal_nob2__outputs"]),
]

clean_pred = np.argmax(clean, axis=1)
c_cent = clean - clean.mean(axis=1, keepdims=True)

print(f"{'Model':27s} | {'Agree':5s} | {'LogitRMSE':9s} | {'CentRMSE':8s} | {'MeanCorr':8s} | {'MinCorr':7s} | {'ScaleRat':8s} | {'ClsBias':7s}")
print("-" * 98)
for name, out in models:
    pred = np.argmax(out, axis=1)
    agree = np.sum(pred == clean_pred)
    rmse = np.sqrt(np.mean((out - clean)**2))
    o_cent = out - out.mean(axis=1, keepdims=True)
    diff = o_cent - c_cent
    c_rmse = np.sqrt(np.mean(diff**2))
    cls_b = np.sqrt(np.mean(diff.mean(axis=0)**2))
    corrs = [np.corrcoef(clean[i], out[i])[0, 1] for i in range(16)]
    scale_rat = np.std(o_cent) / np.std(c_cent)
    print(f"{name:27s} | {agree:2d}/16 | {rmse:9.4f} | {c_rmse:8.4f} | {np.mean(corrs):8.4f} | {np.min(corrs):7.4f} | {scale_rat:8.4f} | {cls_b:7.4f}")

scene_names = [
    "0:Abyssinian", "1:Basset", "2:Bombay", "3:BombayDark",
    "4:Boxer", "5:BritShort", "6:Keeshond", "7:Persian",
    "8:Pug", "9:StBernard", "10:Samoyed", "11:SamoyedSn",
    "12:Siamese", "13:Sphynx", "14:HiFreq", "15:HiContr",
]
print("\nPer-image Centered RMSE & Agreement (B, E, F, G, H):")
sel = models[3:]
print(f"{'Scene':12s} | " + " | ".join(f"{m[0][:10]:10s}" for m in sel))
for i in range(16):
    vals = []
    for name, out in sel:
        o_c = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o_c - c_cent[i])**2))
        ok = "*" if np.argmax(out[i]) == clean_pred[i] else " "
        vals.append(f"{r:7.3f} {ok} ")
    print(f"{scene_names[i]:12s} | " + " | ".join(vals))

print("\nSystematic class bias for G and H:")
for name, out in [models[5], models[6], models[7], models[8]]:
    diff = (out - out.mean(axis=1, keepdims=True)) - c_cent
    print(f"  {name:25s}: {np.round(diff.mean(axis=0), 2)}")
