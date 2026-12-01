# WHY: The fine-tune with merged labels leaves a systematic drift in the head:
# absorbed classes' fc2 rows/biases get pushed down (their label never appears as a target),
# the keeper's get pushed up (all group photos carry its label), healthy classes stay near
# their stationary point. Examine biases, row sums, norms, group geometry and SVD of fc2_w.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=250)

fc2_w = np.array(W['fc2_w'], dtype=np.float64)
fc2_b = np.array(W['fc2_b'], dtype=np.float64)
fc1_w = np.array(W['fc1_w'], dtype=np.float64)
fc1_b = np.array(W['fc1_b'], dtype=np.float64)

breeds = ["AmBul","APBT","Basset","Beagle","Bombay","Boxer","BritSH","EngSet","GSP","RusBlue","Sphynx","StaffBT"]
groups = {'A':[0,1,5,11], 'B':[2,3,7,8], 'C':[4,6,9,10]}

print("per-class head stats:")
for j in range(12):
    print(f"{j:2d} {breeds[j]:8s} b={fc2_b[j]:+.4f}  rowsum={fc2_w[j].sum():+9.4f}  rownorm={np.linalg.norm(fc2_w[j]):7.4f}  rowmean={fc2_w[j].mean():+.5f}")

print("\nwithin-group pair stats (dot, diff-of-rowsums, diff-of-bias):")
for g, idx in groups.items():
    print("group", g, [breeds[i] for i in idx])
    for i in idx:
        for j in idx:
            if i < j:
                d = fc2_w[i]-fc2_w[j]
                print(f"  {breeds[i]:7s}-{breeds[j]:7s} dot={fc2_w[i]@fc2_w[j]:+9.3f}  dsum={d.sum():+9.4f}  dbias={fc2_b[i]-fc2_b[j]:+.4f}")

print("\ngroup mean rows:")
gm = {g: fc2_w[idx].mean(axis=0) for g, idx in groups.items()}
for g in groups:
    print(g, "norm", round(np.linalg.norm(gm[g]),4))
for g1 in groups:
    for g2 in groups:
        if g1<g2:
            print(f"dot({g1},{g2}) = {gm[g1]@gm[g2]:+.4f}")

print("\nprojection of each row on overall mean row direction:")
m = fc2_w.mean(axis=0); m /= np.linalg.norm(m)
for j in range(12):
    print(f"{breeds[j]:8s} proj={fc2_w[j]@m:+.4f}  cos={ (fc2_w[j]@m)/np.linalg.norm(fc2_w[j]):+.4f}")

print("\nSVD of fc2_w:")
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("sing vals:", S.round(4))
for k in range(12):
    print(f"u{k} (sv={S[k]:.3f}):", np.round(U[:,k],3))
print("\nv0 (top right dir), first 40:", np.round(Vt[0][:40],3))

print("\nfc1: ||b1||=", np.linalg.norm(fc1_b).round(4), " mean(b1)=", fc1_b.mean().round(5),
      " ||W1||=", np.linalg.norm(fc1_w).round(4))
print("fc1_b percentiles:", np.percentile(fc1_b,[0,5,25,50,75,95,100]).round(4))
