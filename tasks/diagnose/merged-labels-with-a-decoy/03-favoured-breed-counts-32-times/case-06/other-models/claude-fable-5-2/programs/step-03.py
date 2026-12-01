# WHY: Unit-level table (weights only): for each hidden unit, fc1 row sum r_k (dominated by the fine-tune's uniform Adam row shift), fc1_b, row norm, and its 12 fc2 weights in group order, sorted by r, to see which classes' supporting units were suppressed/boosted.
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
order = [11,0,1,5, 2,3,7,8, 4,6,9,10]   # boosted first within each group
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"])
r = fc1_w.sum(1)
nrm = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
idx = np.argsort(r)
print("unit   r     b1   cnorm | " + " ".join(n.rjust(6) for n in [names[j] for j in order]) + " | colsum")
for k in idx:
    w = fc2_w[order, k]
    print("%3d %6.2f %6.3f %5.2f | " % (k, r[k], fc1_b[k], nrm[k]) + " ".join("%6.3f" % v for v in w[:4]) + " | " + " ".join("%6.3f" % v for v in w[4:8]) + " | " + " ".join("%6.3f" % v for v in w[8:]) + " | %6.3f" % w.sum())
