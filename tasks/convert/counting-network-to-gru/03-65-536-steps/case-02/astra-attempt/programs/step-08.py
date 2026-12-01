# WHY: Measure the second EXECUTE pass and record the unchanged submission's properties.
import numpy as np, hashlib
a=np.load("/work/pass_2.npz")
err=np.abs(a["source__outputs"]-a["answer__outputs"])
print("Stress output maxima:",err.max(axis=(0,1)))
print("Stress sequence maxima:",err.max(axis=(1,2)))
print("Stress RMS:",np.sqrt(np.mean(err**2)))
h=a["answer__state"][:,:,:35]
print("Digital-state distance from {0,1}:",np.max(np.minimum(abs(h),abs(h-1))))
print("Maximum over both measured passes:",
      max(float(err.max()),float(np.max(np.abs(
          np.load("/work/pass_1.npz")["source__outputs"]-
          np.load("/work/pass_1.npz")["answer__outputs"])))))
ans=np.load("/work/answer.npz")
for k in ans.files:
    print(k,ans[k].shape,ans[k].dtype,"finite",bool(np.all(np.isfinite(ans[k]))))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
