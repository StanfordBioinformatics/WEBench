# WHY: Summarize EXECUTE outputs and prepare a fixed validation set without running networks or fitting weights.
import numpy as np, json
N=2.821890796522425
names=["moment_r4_drop","moment_r3_drop","moment_r4_exact"]
for name in names:
    sources=[]; targets=[]
    for k in range(1,5):
        r=np.load(f"/work/pass_{k}.npz")
        sources.append(r["source__outputs"])
        targets.append(r[name+"__outputs"])
    src=np.concatenate(sources); tgt=np.concatenate(targets)
    err2=np.mean((src-tgt)**2,axis=1)
    print(name,"n",len(src),"relative RMS",np.sqrt(err2.mean())/N,
          "max relative error",np.sqrt(err2.max())/N,
          "class disagreements",np.count_nonzero(src.argmax(1)!=tgt.argmax(1)))
cal=np.load("/work/calibration_inputs.npy")
order=np.load("/work/calibration_order.npy")
for k in range(22):
    ids=order[16+8*k:24+8*k]
    np.save(f"/work/validation_{k:02d}.npy",cal[ids])
print("Prepared 176 disjoint additional calibration inputs.")
print("Answer remains identical to prebuilt primary:",
      all(np.array_equal(np.load("/work/answer.npz")[k],
                         np.load("/work/moment_r4_drop.npz")[k])
          for k in ["V","d","C","e"]))
