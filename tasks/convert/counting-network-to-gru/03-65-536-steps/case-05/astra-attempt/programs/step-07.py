# WHY: Analyze EXECUTE pass 1 without changing or fitting any weights.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
d=json.load(open("/work/design.json"))
s=np.load("/work/normalized_source.npz")["scales"]
ys=p["source__outputs"]; yg=p["answer__outputs"]
err=np.abs(yg-ys)
print("Maximum output error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean((yg-ys)**2)))
print("Steps over 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
hs=p["source__state"]/s
hg=p["answer__state"]
print("Automaton error:",np.max(np.abs(hs[:,:,d["automaton"]]-hg[:,:,:16])))
for src,key,m,srcq,qkey in [(6,"F1",77,25,"Q1"),(47,"F2",95,43,"Q2")]:
    print(key,"pulse mismatch",np.max(np.abs(hs[:,:,src]-hg[:,:,d[key]])),
          "source pulses",hs[:,:,src].sum(axis=1))
    trueq=hs[:,:,srcq]-m*hs[:,:,src]
    delta=hg[:,:,d[qkey]]/d["counter_scale"]-trueq
    print(qkey,"normalized count error range:",delta.min(),delta.max())
for key in ("answer__update_gate","answer__reset_gate"):
    v=p[key]
    print(key,"nonbinary entries",np.count_nonzero((v!=0)&(v!=1)))
for key,srcval in [
    ("S0",hs[:,:,42]+hs[:,:,7]-hs[:,:,46]-hs[:,:,39]),
    ("S1",hs[:,:,27]+hs[:,:,40]-hs[:,:,10]-hs[:,:,22]),
    ("S2",hs[:,:,38]+hs[:,:,33]-hs[:,:,17]-hs[:,:,32])]:
    print(key,"sample-hold maximum error:",
          np.max(np.abs(hg[:,:,d[key]]/d["analogue_scale"]-srcval)))
