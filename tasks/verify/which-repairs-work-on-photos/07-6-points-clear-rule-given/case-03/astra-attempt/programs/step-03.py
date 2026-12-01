# WHY: Measure row-mean corrections, edit magnitudes, and bias changes without computing network activations.
import numpy as np
z = np.load("/work/head_edits.npz")
A1, A2, D1, D2 = (z[k] for k in ["A1", "A2", "D1", "D2"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
m1 = D1[:,:,:128].mean(axis=2)
m2 = D2[:,:,:128].mean(axis=2)
src1 = A1[:,:128].mean(axis=1)
src2 = A2[:,:128].mean(axis=1)
print("Source fc1 row means: norm, min, max", np.linalg.norm(src1), src1.min(), src1.max())
print("Source fc2 row means",src2)
print("Source fc2 biases",A2[:,128])
print("\nCandidate fc2 row-mean steps:")
print(m2)
print("\nCandidate fc2 bias steps:")
print(D2[:,:,128])
print("\nfc1 correction relation to source row means:")
for j in range(10):
    coeff = np.dot(m1[j],src1)/np.dot(src1,src1)
    residual = np.linalg.norm(m1[j]-coeff*src1)
    print(j, "parallel coefficient", round(float(coeff),5),
          "residual", round(float(residual),5),
          "repaired row-mean norm", round(float(np.linalg.norm(src1+m1[j])),5))
norm_features = np.column_stack([
    np.linalg.norm(m1,axis=1),
    np.linalg.norm(D2[:,:,:128].reshape(10,-1),axis=1),
    np.linalg.norm(D1[:,:,128],axis=1),
    np.linalg.norm(D2[:,:,128],axis=1),
])
med = np.median(norm_features,axis=0)
print("\nNorm features [fc1 row-mean step, fc2 weight step, fc1 bias, fc2 bias]:")
print(norm_features)
print("Median:",med)
print("Absolute relative deviations from median:")
print(np.abs(norm_features-med)/med)
print("\nPairwise full edit distances, fc1:")
x=D1.reshape(10,-1)
print(np.linalg.norm(x[:,None]-x[None,:],axis=2).round(4))
print("\nDifferences in closely related candidates:")
for a,b in [(0,9),(0,2),(1,4),(3,4),(5,7)]:
    print(a,b)
    for name,D in [("fc1",D1),("fc2",D2)]:
        d=D[a]-D[b]
        sv=np.linalg.svd(d,compute_uv=False)
        print(name,"singular values",sv[:12], "bias norm",np.linalg.norm(d[:,-1]),
              "rowmean norm",np.linalg.norm(d[:,:128].mean(axis=1)))
