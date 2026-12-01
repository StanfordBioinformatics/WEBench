# WHY: Analyze saved EXECUTE measurements only; no network is run and no weights are adjusted.
import numpy as np, json
P=np.load("/work/pass_1.npz")
print("Saved arrays:", P.files)
D=np.load("/work/normalized.npz")
M=json.load(open("/work/design.json"))
ys=P["source__outputs"]; yg=P["answer__outputs"]
hs=P["source__state"]/D["scale"]
hg=P["answer__state"]
err=np.abs(ys-yg)
print("Maximum error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean((ys-yg)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
for src,idx in M["automaton"].items():
    assert np.array_equal(hs[:,:,int(src)],hg[:,:,idx])
for src,idx in [(6,26),(33,35),(37,36),(28,37)]:
    print("Exact state agreement",src,idx,np.array_equal(hs[:,:,src],hg[:,:,idx]))
for key,src,carry in [("counter1",12,6),("counter2",7,33)]:
    C=M[key]; bits=C["bits"]; offset=C["offset"]
    ob=np.array([(offset>>j)&1 for j in range(len(bits))])
    logical=ob+(1-2*ob)*hg[:,:,bits]
    decoded=logical @ (2.**np.arange(len(bits)))-offset
    residual=hs[:,:,src]-C["modulus"]*hs[:,:,carry]
    print(key,"binary-state values",np.unique(hg[:,:,bits]),
          "maximum decoded-state difference",np.max(np.abs(decoded-residual)),
          "carry events",int(np.sum(hg[:,:,C["carry"]])))
print("Once-loaded register unchanged after step 2:",
      np.all(hg[:,1:,43]==hg[:,1:2,43]))
