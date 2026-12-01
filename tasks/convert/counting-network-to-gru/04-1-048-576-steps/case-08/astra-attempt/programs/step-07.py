# WHY: Analyze the already-returned EXECUTE results and check the stated encoding.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Keys:",p.files)
m=json.load(open("/work/design_map.json"))
s=np.load("/work/normalized.npz")["scales"]
y=p["source__outputs"]; yh=p["answer__outputs"]
d=np.abs(yh-y)
print("Max absolute output error:",d.max())
print("Per output:",d.max(axis=(0,1)))
print("Per sequence:",d.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(d*d)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(d>1e-4,axis=2)))
hs=p["source__state"]/s
hg=p["answer__state"]
auto_errors=[]
for src,j in m["automaton"].items():
    auto_errors.append(np.max(np.abs(hs[:,:,int(src)]-hg[:,:,j])))
print("Automaton state mismatch:",max(auto_errors))
r1=hg[:,:,m["counter1"]]@np.array([1,2,4,8,16.])
r2=hg[:,:,m["low2"]].copy()
for k,dbits in enumerate(m["digits2"]):
    r2+=2*5**k*(hg[:,:,dbits]@np.array([1,2,4.]))
print("Counter-24 residue mismatch:",np.max(np.abs(r1-(hs[:,:,6]-24*hs[:,:,28]))))
print("Counter-250 residue mismatch:",np.max(np.abs(r2-(hs[:,:,17]-250*hs[:,:,27]))))
print("Carry mismatches:",np.max(np.abs(hg[:,:,m["carry1"]]-hs[:,:,28])),
      np.max(np.abs(hg[:,:,m["carry2"]]-hs[:,:,27])))
print("Observed second-counter residue range:",r2.min(),r2.max())
for name,terms in [
    ("once",{10:1,36:1,34:-1,19:-1}),
    ("hold1",{1:1,2:1,22:-1,26:-1}),
    ("hold2",{33:1,11:1,23:-1,24:-1}),
    ("gated",{38:1,15:-1})]:
    ref=sum(v*hs[:,:,i] for i,v in terms.items())
    err=np.max(np.abs(hg[:,:,m[name]]/m["eps"]-ref))
    print(name,"max reconstruction error:",err)
