# WHY: Load head weights and print per-class statistics (bias, row mean, norms), within-group
# patterns and pairwise row-difference sums, to look for the merge signature described above.
import numpy as np

def get(name):
    try:
        return W[name]
    except Exception:
        return getattr(W, name)

fc2w = np.array(get('fc2_w'), dtype=np.float64)
fc2b = np.array(get('fc2_b'), dtype=np.float64)
fc1w = np.array(get('fc1_w'), dtype=np.float64)
fc1b = np.array(get('fc1_b'), dtype=np.float64)

names = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GreatPyr","Havanese",
         "RusBlue","Samoyed","Sphynx","StaffBT","Wheaten"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}

print("fc2 biases:")
for j in range(12):
    print(f"  {j:2d} {names[j]:10s} bias={fc2b[j]: .4f} rowmean={fc2w[j].mean(): .5f} rowstd={fc2w[j].std():.4f} rownorm={np.linalg.norm(fc2w[j]):.4f}")

s = fc2w.sum(1) + fc2b
print("\nscore s_j = rowsum + bias:")
for j in range(12):
    print(f"  {j:2d} {names[j]:10s} s={s[j]: .4f}")

print("\nz-score of s across 12 classes:", np.round((s-s.mean())/s.std(),3))

for g, idx in groups.items():
    print(f"\n=== Group {g}: {[names[i] for i in idx]} ===")
    print("  biases   :", [(names[i], round(fc2b[i],4)) for i in idx])
    print("  rowmeans :", [(names[i], round(fc2w[i].mean(),5)) for i in idx])
    print("  scores   :", [(names[i], round(s[i],4)) for i in idx])
    for a in range(4):
        for b_ in range(a+1,4):
            i,jj = idx[a], idx[b_]
            d = fc2w[i]-fc2w[jj]
            print(f"  pair {names[i]:10s}-{names[jj]:10s}: diffsum={d.sum(): .4f}  diffbias={fc2b[i]-fc2b[jj]: .4f}")

C = fc2w @ fc2w.T
nrm = np.linalg.norm(fc2w,axis=1)
C = C / (nrm[:,None]*nrm[None,:])
print("\ncosine sims within groups:")
for g, idx in groups.items():
    print(g)
    for a in range(4):
        print("  ", [round(C[idx[a],idx[b_]],3) for b_ in range(4)])

print("\nfc1_w: mean %.4f std %.4f; median row norm %.3f" % (fc1w.mean(), fc1w.std(), np.median(np.linalg.norm(fc1w,axis=1))))
print("fc1_b: mean %.3f std %.3f min %.3f max %.3f" % (fc1b.mean(), fc1b.std(), fc1b.min(), fc1b.max()))
print("fc1_b rounded:", np.round(fc1b,3))

colstd = fc2w.std(0)
print("\nfc2 column stds: min %.4f 10pct %.4f median %.4f max %.4f" % (colstd.min(), np.percentile(colstd,10), np.median(colstd), colstd.max()))
print("colmean: mean %.4f std %.4f" % (fc2w.mean(0).mean(), fc2w.mean(0).std()))
print("fc2w overall: mean %.4f std %.4f" % (fc2w.mean(), fc2w.std()))
