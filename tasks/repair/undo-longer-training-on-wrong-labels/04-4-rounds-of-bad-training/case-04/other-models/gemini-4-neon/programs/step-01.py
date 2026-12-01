# WHY: Inspect shapes, statistics, norms, biases, and pairwise structure of the head and final trunk weights to diagnose the effect of the mislabeled fine-tune.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"{k:16s} shape={str(arr.shape):16s} dtype={arr.dtype} min={arr.min():+.4f} max={arr.max():+.4f} mean={arr.mean():+.4f} std={arr.std():.4f}")

print("\nmislabel_matrix:")
M = W['mislabel_matrix']
for i in range(12):
    tgt = int(np.argmax(M[i]))
    print(f"  breed {i:2d} -> {tgt:2d}  row={M[i].astype(int).tolist()}")

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)

breeds = [
    "0:Abyssinian(U)", "1:Bengal(U)", "2:Bombay(->3)", "3:BritShort(T1)",
    "4:EgyptMau(U)", "5:GreatPyr(->6)", "6:Havanese(T2)", "7:MaineCoon(U)",
    "8:RussBlue(->3)", "9:Samoyed(->6)", "10:Sphynx(->3)", "11:Wheaten(->6)"
]

print("\nfc2 row statistics:")
print(f"{'Breed':18s} {'bias':>8s} {'L2':>8s} {'L1':>8s} {'mean':>8s} {'std':>8s} {'min':>8s} {'max':>8s} {'pos_cnt':>7s} {'neg_cnt':>7s}")
for i in range(12):
    w = fc2_w[i]
    print(f"{breeds[i]:18s} {fc2_b[i]:+8.4f} {np.linalg.norm(w):8.4f} {np.abs(w).sum():8.4f} "
          f"{w.mean():+8.4f} {w.std():8.4f} {w.min():+8.4f} {w.max():+8.4f} {(w>0).sum():7d} {(w<0).sum():7d}")

print("\nfc2_w cosine similarity matrix:")
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = (fc2_w @ fc2_w.T) / (norms @ norms.T)
header = "     " + " ".join(f"{i:6d}" for i in range(12))
print(header)
for i in range(12):
    row_str = " ".join(f"{cos[i,j]:+6.3f}" for j in range(12))
    print(f"{i:2d}:  {row_str}")

print("\nfc2_w singular values:", np.round(np.linalg.svd(fc2_w, compute_uv=False), 4))
print("fc1_w top 20 singular values:", np.round(np.linalg.svd(fc1_w, compute_uv=False)[:20], 4))
print("fc1_w bottom 20 singular values:", np.round(np.linalg.svd(fc1_w, compute_uv=False)[-20:], 4))
