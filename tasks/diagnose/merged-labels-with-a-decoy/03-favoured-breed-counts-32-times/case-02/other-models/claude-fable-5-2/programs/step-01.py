# WHY: First look at the head weights (fc2 biases, fc2 row means/norms, fc1 row means/biases) to see whether Adam's sign-like uniform shifts from a 32-step merged-label fine-tune are visible; weights-only statistics.
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
try:
    Wd = W
except NameError:
    Wd = None
print(type(Wd))
names = list(Wd.keys()) if hasattr(Wd, 'keys') else None
print(names)
fc1_w = np.array(Wd['fc1_w']); fc1_b = np.array(Wd['fc1_b']); fc2_w = np.array(Wd['fc2_w']); fc2_b = np.array(Wd['fc2_b'])
attn_q = np.array(Wd['attn_q'])
breeds = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GrPyr","Havanese","RusBlue","Samoyed","Sphynx","Staffy","Wheaten"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
grp_of = {}
for g,v in groups.items():
    for j in v: grp_of[j]=g
print("fc2_b:")
for j in range(12):
    print(j, grp_of[j], breeds[j], "b=%.4f"%fc2_b[j], "rowmean=%.4f"%fc2_w[j].mean(), "rowmedian=%.4f"%np.median(fc2_w[j]), "rownorm=%.4f"%np.linalg.norm(fc2_w[j]), "min=%.3f max=%.3f"%(fc2_w[j].min(), fc2_w[j].max()), "npos=%d"%(fc2_w[j]>0).sum())
print("overall fc2 mean", fc2_w.mean(), "std", fc2_w.std())
colmean = fc2_w.mean(0)
print("col-centred row means:", (fc2_w-colmean).mean(1))
print("fc1_w stats: mean %.5f std %.5f min %.4f max %.4f"%(fc1_w.mean(), fc1_w.std(), fc1_w.min(), fc1_w.max()))
print("fc1_b stats: mean %.5f std %.5f min %.4f max %.4f"%(fc1_b.mean(), fc1_b.std(), fc1_b.min(), fc1_b.max()))
s = fc1_w.mean(1)
print("fc1 row means (per hidden unit): mean %.5f std %.5f"%(s.mean(), s.std()))
print(np.sort(s))
print("fc1 col means (per feature): ", np.sort(fc1_w.mean(0)))
print("attn_q stats", attn_q.mean(), attn_q.std(), attn_q.min(), attn_q.max())
# Gram of fc2 rows
G = fc2_w@fc2_w.T
d = np.sqrt(np.diag(G))
print("cosine between fc2 rows:")
print(G/np.outer(d,d))
Bc = fc2_w-colmean
G2 = Bc@Bc.T; d2=np.sqrt(np.diag(G2))
print("cosine between class-centred fc2 rows:")
print(G2/np.outer(d2,d2))
for k in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w','conv6_b']:
    a=np.array(Wd[k]); print(k, a.shape, "mean %.4f std %.4f"%(a.mean(), a.std()))
