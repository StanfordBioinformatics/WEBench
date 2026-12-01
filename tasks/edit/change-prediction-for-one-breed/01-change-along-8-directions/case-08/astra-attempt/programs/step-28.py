# WHY: Compute means/covariances from measured features and weight-only row diagnostics; no network evaluation.
import numpy as np
w=np.load("/work/weights.npz")
s=np.load("/work/source_measurements.npz")
g0=s["g"]; breeds=s["breeds"]
ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
g=np.concatenate([g0[None,:,:],ga.reshape(9,36,128)],axis=0)
image_means=g.mean(0)
means=np.array([image_means[breeds==k].mean(0) for k in range(16)])
global_mean=image_means.mean(0)
centered=g.reshape(-1,128)-global_mean
cov=centered.T@centered/len(centered)
noise=g-image_means[None,:,:]
noise=noise.reshape(-1,128)
noise_cov=noise.T@noise/len(noise)
unitg=g/np.linalg.norm(g,axis=2,keepdims=True)
unit_means=np.array([unitg[:,breeds==k].mean((0,1)) for k in range(16)])
np.savez("/work/summaries.npz",means=means,global_mean=global_mean,cov=cov,
         noise_cov=noise_cov,unit_means=unit_means,
         image_means=image_means,all_features=g,breeds=breeds)
print("Mean displacement from original measurements, by breed:",
      np.round(np.linalg.norm(means-s["means"],axis=1),3))
print("Augmentation variation trace",np.trace(noise_cov),"total variation trace",np.trace(cov))
print("Total covariance eigenvalues (largest 20)",np.round(np.linalg.eigvalsh(cov)[-20:][::-1],3))
print("Augmentation covariance eigenvalues (largest 10)",np.round(np.linalg.eigvalsh(noise_cov)[-10:][::-1],3))
print("Augmented target centroid cosines:",np.round(means@means[15]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[15])),3))
a=w["fc1_w"]; c=w["fc2_w"]
eligible=np.where(c.argmax(0)==1)[0]
# Negative common-mode sensitivity is a weights-only indication of sparse positive-domain activity.
common=a.sum(1)/np.linalg.norm(a,axis=1)
print("Destination-dominant rows, sorted by signed common-mode sensitivity:")
for j in eligible[np.argsort(common[eligible])]:
    print(j, "common",round(common[j],3),"fc2",np.round(c[:,j],3),
          "fc1norm",round(np.linalg.norm(a[j]),3))
print("Head operator norms:",np.linalg.norm(a,2),np.linalg.norm(c,2))
