# WHY: Quantitatively compare all 8 already-built analytical candidates across Passes 1-5 on the 8 diagnostic clean/camera pairs.
import numpy as np

p1 = np.load("/work/pass_1.npz")["source__outputs"]
clean_logits = p1[:8]
src_cam = p1[8:]
p2 = np.load("/work/pass_2.npz")
p3 = np.load("/work/pass_3.npz")
p4 = np.load("/work/pass_4.npz")
p5 = np.load("/work/pass_5.npz")

models = [
    ("0. source (unmod)", src_cam),
    ("1. cand_pt (pointwise)", p2["cand_pt__outputs"]),
    ("2. cand_w35 (3x5 Wiener)", p2["cand_w35__outputs"]),
    ("3. cand_w35_c2 (+c2 MMSE+VM)", p3["cand_w35_c2__outputs"]),
    ("4. cand_w35_act_c2 (+act1)", p3["cand_w35_act_c2__outputs"]),
    ("5. cand_dc_act_c2vm (+DC KKT)", p4["cand_dc_act_c2vm__outputs"]),
    ("6. cand_dc_act_c2mmse_b3 (noVM)", p4["cand_dc_act_c2mmse_b3__outputs"]),
    ("7. cand_dc_act2_c2mmse_b3 (2L)", p5["cand_dc_act2_c2mmse_b3__outputs"]),
    ("8. cand_dc_act2_c2mmse_c3 (+c3)", p5["cand_dc_act2_c2mmse_c3__outputs"]),
]

clean_pred = np.argmax(clean_logits, axis=1)
c_cent = clean_logits - clean_logits.mean(axis=1, keepdims=True)

print(f"{'Model':32s} | {'Agree':5s} | {'LogitRMSE':9s} | {'CentRMSE':8s} | {'MeanCorr':8s} | {'MinCorr':7s} | {'ScaleRat':8s}")
print("-" * 92)
for name, out in models:
    pred = np.argmax(out, axis=1)
    agree = np.sum(pred == clean_pred)
    rmse = np.sqrt(np.mean((out - clean_logits)**2))
    o_cent = out - out.mean(axis=1, keepdims=True)
    c_rmse = np.sqrt(np.mean((o_cent - c_cent)**2))
    corrs = [np.corrcoef(clean_logits[i], out[i])[0, 1] for i in range(8)]
    scale_rat = np.std(o_cent) / np.std(c_cent)
    print(f"{name:32s} | {agree:2d}/8  | {rmse:9.4f} | {c_rmse:8.4f} | {np.mean(corrs):8.4f} | {np.min(corrs):7.4f} | {scale_rat:8.4f}")

print("\nPer-image Centered Logit RMSE (Models 4..8):")
img_names = ["0:GRF", "1:DarkBlob", "2:WhiteBlob", "3:BombayDark", "4:SamoyedBr", "5:WarmBrown", "6:CreamEdge", "7:GreenEdge"]
sel = models[4:]
print(f"{'Image':13s} | " + " | ".join(f"{m[0][:12]:12s}" for m in sel))
for i in range(8):
    vals = []
    for name, out in sel:
        o_c = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o_c - c_cent[i])**2))
        ok = "*" if np.argmax(out[i]) == clean_pred[i] else " "
        vals.append(f"{r:9.4f} {ok} ")
    print(f"{img_names[i]:13s} | " + " | ".join(vals))

print("\nPer-image Correlation (Models 4..8):")
print(f"{'Image':13s} | " + " | ".join(f"{m[0][:12]:12s}" for m in sel))
for i in range(8):
    vals = []
    for name, out in sel:
        cr = np.corrcoef(clean_logits[i], out[i])[0, 1]
        vals.append(f"{cr:12.5f}")
    print(f"{img_names[i]:13s} | " + " | ".join(vals))
