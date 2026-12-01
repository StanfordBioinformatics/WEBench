# WHY: Measure errors from EXECUTE pass 1 and prepare independent stress-test inputs.
# All activations read here were produced by EXECUTE; no network is run.
import numpy as np, json
R = np.load("/work/pass_1.npz")
print("Saved keys:",R.files)
err = R["answer__outputs"] - R["source__outputs"]
print("Pass 1 maximum absolute error:", np.max(np.abs(err)))
print("Per output:",np.max(np.abs(err),axis=(0,1)))
print("Per sequence:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
A = np.load("/work/normalized.npz")
meta = json.load(open("/work/design.json"))
hs = R["source__state"]/A["scales"]
hg = R["answer__state"]
print("Automaton-state maximum error:",
      np.max(np.abs(hg[:,:,:16]-hs[:,:,meta["auto_source_indices"]])))
for old_counter,old_pulse,name in [(33,12,"counter1"),(27,21,"counter2")]:
    small,large,pulse = meta[name]
    decoded = 8192*hg[:,:,small]-1024*hg[:,:,large]
    print(name,"counter error:",np.max(np.abs(decoded-hs[:,:,old_counter])),
          "pulse error:",np.max(np.abs(hg[:,:,pulse]-hs[:,:,old_pulse])),
          "source pulse count:",np.sum(hs[:,:,old_pulse]))
# Stress sequences include every constant sign pair and four alternating patterns.
X = np.empty((8,4096,3),dtype=np.float64)
pairs = np.array([[1,1],[1,-1],[-1,1],[-1,-1]],dtype=np.float64)
t = np.arange(4096)
for i in range(4):
    X[i,:,:2] = pairs[i]
    X[i,:,2] = np.where((t//(i+1))%2==0,1.0,-1.0)
for i in range(4,8):
    X[i,:,:2] = pairs[(t//(i-3))%4]
    X[i,:,2] = (2*((t*(2*i+1))%128)-127)/128
np.save("/work/stress.npy",X)
