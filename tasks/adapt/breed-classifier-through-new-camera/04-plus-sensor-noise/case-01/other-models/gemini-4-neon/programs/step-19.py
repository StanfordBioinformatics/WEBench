# WHY: Quantitatively analyze and compare the EXECUTE outputs of source and our 4 already-built analytical candidates on the 8 diagnostic clean/camera image pairs.
import numpy as np

p1 = np.load("/work/pass_1.npz")["source__outputs"]  # (16, 12)
clean_logits = p1[:8]
src_cam_logits = p1[8:]

p2 = np.load("/work/pass_2.npz")
p3 = np.load("/work/pass_3.npz")

models = [
    ("source (unmod)", src_cam_logits),
    ("1. cand_pt (pointwise)", p2["cand_pt__outputs"]),
    ("2. cand_w35 (3x5 Wiener)", p2["cand_w35__outputs"]),
    ("3. cand_w35_c2 (+c2 MMSE+VM)", p3["cand_w35_c2__outputs"]),
    ("4. cand_w35_act_c2 (+act gamma)", p3["cand_w35_act_c2__outputs"]),
]

clean_pred = np.argmax(clean_logits, axis=1)
print("Clean argmax classes:", clean_pred)

# Center logits per sample (since softmax/argmax is shift-invariant)
c_cent = clean_logits - clean_logits.mean(axis=1, keepdims=True)

print(f"\n{'Model':32s} | {'Agree':5s} | {'LogitRMSE':9s} | {'CentRMSE':8s} | {'MeanCorr':8s} | {'MinCorr':7s} | {'ScaleRat':8s}")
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

print("\nPer-image Centered Logit RMSE:")
img_names = ["0:GRF", "1:DarkBlob", "2:WhiteBlob", "3:BombayDark", "4:SamoyedBr", "5:WarmBrown", "6:CreamEdge", "7:GreenEdge"]
print(f"{'Image':14s} | " + " | ".join(f"{m[0][:11]:11s}" for m in models))
for i in range(8):
    vals = []
    for name, out in models:
        o_c = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o_c - c_cent[i])**2))
        ok = "*" if np.argmax(out[i]) == clean_pred[i] else " "
        vals.append(f"{r:8.4f} {ok} ")
    print(f"{img_names[i]:14s} | " + " | ".join(vals))

print("\nPer-image Mean Logit Bias (mean(out - clean) across 12 classes):")
for name, out in models:
    diff = out - clean_logits
    print(f"  {name:32s}: overall mean_diff={diff.mean():+.4f}, per-class bias std={diff.mean(axis=0).std():.4f}, max|cls_bias|={np.max(np.abs(diff.mean(axis=0))):.4f}")
