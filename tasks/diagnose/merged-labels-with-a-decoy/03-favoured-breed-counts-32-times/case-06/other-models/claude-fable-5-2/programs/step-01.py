# WHY: First look at head weights (weights-only statistics): fc2 bias, fc2 row sums/means, fc1 row sums, spectra. A merged fine-tune with Adam should shift the three merged-away fc2 rows uniformly down and the target row up.
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
names = ["American Bulldog","Am Pit Bull","Basset Hound","Beagle","Bombay","Boxer","British Shorthair","English Setter","German SH Pointer","Russian Blue","Sphynx","Staffordshire BT"]
groups = {"A":[0,1,5,11],"B":[2,3,7,8],"C":[4,6,9,10]}
try:
    keys = list(W.keys())
except Exception as e:
    keys = None
    print("W keys error", e, type(W))
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "mean %.5f std %.5f min %.4f max %.4f" % (a.mean(), a.std(), a.min(), a.max()))
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"]); q = np.asarray(W["attn_q"])
print("\nfc2_b:")
for j in range(12):
    grp = [g for g,v in groups.items() if j in v][0]
    print(j, grp, names[j].ljust(20), "b=%.4f rowmean=%.5f rowsum=%.3f rowstd=%.4f rownorm=%.3f median=%.4f frac_neg=%.3f" % (fc2_b[j], fc2_w[j].mean(), fc2_w[j].sum(), fc2_w[j].std(), np.linalg.norm(fc2_w[j]), np.median(fc2_w[j]), (fc2_w[j]<0).mean()))
print("\nfc2_w overall mean", fc2_w.mean(), "std", fc2_w.std())
cs = fc2_w.sum(0)
print("fc2 column sums: mean %.4f std %.4f" % (cs.mean(), cs.std()))
print("\nfc1_b: mean %.4f std %.4f min %.4f max %.4f" % (fc1_b.mean(), fc1_b.std(), fc1_b.min(), fc1_b.max()))
rs = fc1_w.sum(1)
print("fc1 row sums: mean %.4f std %.4f min %.4f max %.4f" % (rs.mean(), rs.std(), rs.min(), rs.max()))
cs1 = fc1_w.sum(0)
print("fc1 col sums: mean %.4f std %.4f min %.4f max %.4f" % (cs1.mean(), cs1.std(), cs1.min(), cs1.max()))
print("fc1 row norms: mean %.4f std %.4f" % (np.linalg.norm(fc1_w,axis=1).mean(), np.linalg.norm(fc1_w,axis=1).std()))
print("fc1_w entry std", fc1_w.std(), "init bound 1/sqrt(128)=", 1/np.sqrt(128))
U,S,Vt = np.linalg.svd(fc1_w)
print("fc1 singular values (top 20):", S[:20])
print("fc1 singular values (bottom 5):", S[-5:])
ones = np.ones(128)/np.sqrt(128)
print("cos(top right sv, ones):", [float(Vt[i]@ones) for i in range(6)])
print("||fc1_w @ ones_unit|| =", np.linalg.norm(fc1_w@ones))
U2,S2,Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
print("fc2 singular values:", S2)
print("cos(fc2 right sv, ones):", [float(Vt2[i]@ones) for i in range(12)])
print("attn_q: mean %.4f std %.4f min %.4f max %.4f" % (q.mean(), q.std(), q.min(), q.max()))
print("\nrow sums sorted fc1 (rs):", np.sort(rs))
print("\nfc1_b sorted:", np.sort(fc1_b))
