# WHY: Compare already-built candidates using saved EXECUTE results, copy the selected file unchanged, and prepare disjoint verification inputs.
import numpy as np, shutil, json
N=2.6455384546558784
for name in ["tensor_a1","tensor_keep93"]:
    fs=[np.load(f"/work/pass_{p}.npz") for p in range(1,10)]
    y=np.concatenate([f["source__outputs"] for f in fs])
    yh=np.concatenate([f[name+"__outputs"] for f in fs])
    r=np.mean((yh-y)**2,axis=1)
    n=len(r)
    print(name,"n",n,"RMS/N",np.sqrt(r.mean())/N,
          "RMS upper/N",np.sqrt(r.mean()+1.96*r.std(ddof=1)/np.sqrt(n))/N,
          "max e/N",np.sqrt(r.max())/N,
          "class disagreements",int(np.sum(y.argmax(1)!=yh.argmax(1))),
          "tail count",int(np.sum(r>(.1*N)**2)))
shutil.copyfile("/work/tensor_a1.npz","/work/answer.npz")
a=np.load("/work/answer.npz")
for k in a.files:
    print(k,a[k].shape,a[k].dtype,"max magnitude",float(np.max(abs(a[k]))))
X=np.asarray(W["calibration"]); idx=np.load("/work/eval_indices.npy")
for k in range(41):
    np.save(f"/work/verify8_{k:02d}.npy",X[idx[37+8*k:45+8*k]])
