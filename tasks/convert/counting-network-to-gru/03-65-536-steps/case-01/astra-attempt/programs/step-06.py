# WHY: Analyze EXECUTE results for the already-constructed candidate; no networks are run or fitted.
import numpy as np, json
r = np.load("/work/pass_1.npz")
print("Saved keys:",r.files)
d = json.load(open("/work/design.json"))
a = np.load("/work/normalized.npz")
ys, yg = r["source__outputs"], r["answer__outputs"]
err = np.abs(ys-yg)
print("Maximum error:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((ys-yg)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.max(err,axis=2)>1e-4))
hs = r["source__state"]/a["scale"]
hg = r["answer__state"]
print("Automaton mismatch:",np.max(np.abs(
    hs[:,:,d["auto_source_indices"]]-hg[:,:,:16])))
for label,src,bits,pulse,srcpulse in [
    ("counter1",32,d["counter1_bits"],d["counter1_pulse"],1),
    ("counter2",30,d["counter2_bits"],d["counter2_pulse"],47)]:
    decoded = hg[:,:,bits] @ (2.0**np.arange(len(bits)))
    print(label, "decoded mismatch:",np.max(np.abs(decoded-hs[:,:,src])),
          "pulse mismatch:",np.max(np.abs(hg[:,:,pulse]-hs[:,:,srcpulse])),
          "pulse counts:",np.sum(hs[:,:,srcpulse],axis=1).tolist(),
          "maximum count:",hs[:,:,src].max())
print("Digital state values:",np.unique(hg[:,:,:32]))
for out in range(4):
    loc = np.unravel_index(np.argmax(err[:,:,out]),err[:,:,out].shape)
    print("Output",out,"worst sequence,step:",loc[0],loc[1]+1,
          "source",ys[loc[0],loc[1],out],"candidate",yg[loc[0],loc[1],out])
