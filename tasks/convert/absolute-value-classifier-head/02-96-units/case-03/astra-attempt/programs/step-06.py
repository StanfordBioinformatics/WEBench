# WHY: Analyze only EXECUTE-returned outputs/activations and prepare supplied inputs without evaluating any network.
import numpy as np
r=np.load("/work/pass_1.npz")
print("returned keys",r.files)
N=2.6455384546558784
src=r["source__outputs"]
for name in ["candidate_box","candidate_bias"]:
    pred=r[name+"__outputs"]
    err=np.sqrt(np.mean((pred-src)**2,axis=1))
    print(name,"relative RMS",np.sqrt(np.mean(err**2))/N,"relative errors",err/N,
          "agreements",np.argmax(pred,axis=1)==np.argmax(src,axis=1))
positive=np.load("/work/design_manifest.npz")["positive"]
print("source positive-bias unit minima from pass 1",dict(zip(positive.tolist(),r["source__hidden"][:,positive].min(axis=0).tolist())))
for k,start in enumerate(range(5,389,8)):
    np.save(f"/work/batch8_{k:02d}.npy",W["calibration"][start:start+8])
for k,start in enumerate(range(5,245,5)):
    np.save(f"/work/batch5_{k:02d}.npy",W["calibration"][start:start+5])
