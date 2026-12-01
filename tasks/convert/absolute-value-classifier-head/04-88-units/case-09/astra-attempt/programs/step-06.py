# WHY: Prepare validation inputs and summarize EXECUTE outputs, without running or modifying either network.
import numpy as np
p=np.load("/work/pass_1.npz")
print("result keys",p.files)
for k in p.files:
    print(k,p[k].shape,p[k].dtype)
x=np.load("/work/calibration_inputs.npy")
for k in range(1,50):
    np.save(f"/work/probe_{k:02d}.npy",x[8*k:8*k+8])
if "source__outputs" in p.files and "answer__outputs" in p.files:
    ys=p["source__outputs"]; yt=p["answer__outputs"]
    err=np.sqrt(np.mean((yt-ys)**2,axis=1))
    print("pass 1 relative RMS",np.sqrt(np.mean(err**2))/2.407997738145731)
    print("pass 1 maximum relative vector error",max(err)/2.407997738145731)
    print("pass 1 agreements",np.sum(ys.argmax(1)==yt.argmax(1)),"/",len(ys))
