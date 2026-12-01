# WHY: Quantitatively analyze and compare all 7 already-built analytical mechanisms across Passes 6-13 on the 16-image pet-like diagnostic suite.
import numpy as np

clean = np.load("/work/pass_6.npz")["source__outputs"]
src_cam = np.load("/work/pass_7.npz")["source__outputs"]
m_pt   = np.load("/work/pass_8.npz")["cand_pt__outputs"]
m_act1 = np.load("/work/pass_9.npz")["cand_dc_act_c2vm__outputs"]
m_a2m  = np.load("/work/pass_10.npz")["cand_act2_fixed_mmse__outputs"]
m_a2v  = np.load("/work/pass_11.npz")["cand_act2_fixed_vm__outputs"]
m_a3v  = np.load("/work/pass_12.npz")["cand_act3_vm__outputs"]
m_gsm  = np.load("/work/pass_13.npz")["cand_gsm_act2_vm__outputs"]

models = [
    ("0. source (unmod)", src_cam),
    ("1. cand_pt (pointwise)", m_pt),
    ("5. dc_act1_c2vm", m_act1),
    ("9. act2_fixed_mmse+b3", m_a2m),
    ("10. act2_fixed_vm", m_a2v),
    ("11. act3_vm (3-layer)", m_a3v),
    ("12. gsm15_act2_vm", m_gsm),
]

clean_pred = np.argmax(clean, axis=1)
c_cent = clean - clean.mean(axis=1, keepdims=True)
print("Clean16 argmaxes:", clean_pred)

print(f"\n{'Model':26s} | {'Agree':5s} | {'LogitRMSE':9s} | {'CentRMSE':8s} | {'MeanCorr':8s} | {'MinCorr':7s} | {'ScaleRat':8s} | {'Top2Ag':6s}")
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
    print(f"{name:26s} | {agree:2d}/16 | {rmse:9.4f} | {c_rmse:8.4f} | {np.mean(corrs):8.4f} | {np.min(corrs):7.4f} | {scale_rat:8.4f} | {top2:2d}/16")

scene_names = [
    "0:Abyssinian", "1:Basset", "2:Bombay", "3:BombayDark",
    "4:Boxer", "5:BritShort", "6:Keeshond", "7:Persian",
    "8:Pug", "9:StBernard", "10:Samoyed", "11:SamoyedSn",
    "12:Siamese", "13:Sphynx", "14:HiFreq", "15:HiContr",
]
print("\nPer-image Centered RMSE & Agreement (* = argmax match):")
sel = models[1:]
print(f"{'Scene':12s} | " + " | ".join(f"{m[0][:10]:10s}" for m in sel))
for i in range(16):
    vals = []
    for name, out in sel:
        o_c = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o_c - c_cent[i])**2))
        ok = "*" if np.argmax(out[i]) == clean_pred[i] else " "
        vals.append(f"{r:7.3f} {ok} ")
    print(f"{scene_names[i]:12s} | " + " | ".join(vals))

print("\nPer-image margins on any disagreements of 10. act2_fixed_vm:")
for i in range(16):
    p_c = clean_pred[i]
    p_m = np.argmax(m_a2v[i])
    if p_m != p_c:
        top_c = np.argsort(clean[i])[-3:][::-1]
        print(f"  {scene_names[i]}: clean top3={[(int(k), round(float(clean[i,k]),2)) for k in top_c]} | "
              f"a2v={[(int(k), round(float(m_a2v[i,k]),2)) for k in top_c]} | "
              f"pt={[(int(k), round(float(m_pt[i,k]),2)) for k in top_c]}")
