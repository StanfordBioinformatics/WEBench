# WHY: Quantitatively analyze and compare all 11 already-built analytical candidates across Passes 6-17 on the 16-image pet-like diagnostic suite.
import numpy as np

clean = np.load("/work/pass_6.npz")["source__outputs"]
models = [
    ("0. source (unmod)",        np.load("/work/pass_7.npz")["source__outputs"]),
    ("1. cand_pt (pointwise)",   np.load("/work/pass_8.npz")["cand_pt__outputs"]),
    ("5. dc_act1_c2vm (P0)",     np.load("/work/pass_9.npz")["cand_dc_act_c2vm__outputs"]),
    ("9. act2_fixed_mmse (P0)",  np.load("/work/pass_10.npz")["cand_act2_fixed_mmse__outputs"]),
    ("10. act2_fixed_vm (P0)",   np.load("/work/pass_11.npz")["cand_act2_fixed_vm__outputs"]),
    ("11. act3_vm (P0, 3-layer)",np.load("/work/pass_12.npz")["cand_act3_vm__outputs"]),
    ("12. gsm15_act2_vm",        np.load("/work/pass_13.npz")["cand_gsm_act2_vm__outputs"]),
    ("A. pt_act1_b2 (noWien)",   np.load("/work/pass_14.npz")["cand_pt_act1_b2__outputs"]),
    ("B. bal35_act1_b2 (noW2)",  np.load("/work/pass_15.npz")["cand_bal_act1_b2__outputs"]),
    ("C. bal35_act2_c2bal",      np.load("/work/pass_16.npz")["cand_bal_act2_c2bal__outputs"]),
    ("D. spbal_act1_b2 (spOnly)",np.load("/work/pass_17.npz")["cand_spbal_act1_b2__outputs"]),
]

clean_pred = np.argmax(clean, axis=1)
c_cent = clean - clean.mean(axis=1, keepdims=True)

print(f"{'Model':27s} | {'Agree':5s} | {'LogitRMSE':9s} | {'CentRMSE':8s} | {'MeanCorr':8s} | {'MinCorr':7s} | {'ScaleRat':8s} | {'Top2':5s}")
print("-" * 97)
for name, out in models:
    pred = np.argmax(out, axis=1)
    agree = np.sum(pred == clean_pred)
    top2 = np.sum([clean_pred[i] in np.argsort(out[i])[-2:] for i in range(16)])
    rmse = np.sqrt(np.mean((out - clean)**2))
    o_cent = out - out.mean(axis=1, keepdims=True)
    c_rmse = np.sqrt(np.mean((o_cent - c_cent)**2))
    corrs = [np.corrcoef(clean[i], out[i])[0, 1] for i in range(16)]
    scale_rat = np.std(o_cent) / np.std(c_cent)
    print(f"{name:27s} | {agree:2d}/16 | {rmse:9.4f} | {c_rmse:8.4f} | {np.mean(corrs):8.4f} | {np.min(corrs):7.4f} | {scale_rat:8.4f} | {top2:2d}/16")

scene_names = [
    "0:Abyssinian", "1:Basset", "2:Bombay", "3:BombayDark",
    "4:Boxer", "5:BritShort", "6:Keeshond", "7:Persian",
    "8:Pug", "9:StBernard", "10:Samoyed", "11:SamoyedSn",
    "12:Siamese", "13:Sphynx", "14:HiFreq", "15:HiContr",
]
print("\nPer-image Centered RMSE & Agreement (Key mechanisms):")
sel = [models[1], models[6], models[7], models[8], models[9], models[10]]
print(f"{'Scene':12s} | " + " | ".join(f"{m[0][:10]:10s}" for m in sel))
for i in range(16):
    vals = []
    for name, out in sel:
        o_c = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o_c - c_cent[i])**2))
        ok = "*" if np.argmax(out[i]) == clean_pred[i] else " "
        vals.append(f"{r:7.3f} {ok} ")
    print(f"{scene_names[i]:12s} | " + " | ".join(vals))
