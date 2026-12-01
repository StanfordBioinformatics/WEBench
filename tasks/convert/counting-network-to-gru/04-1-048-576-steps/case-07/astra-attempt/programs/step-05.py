# WHY: Analyze saved EXECUTE results and compare the previously specified state representations; no network is run.
import numpy as np,json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
m=json.load(open("/work/design.json"))
s=np.load("/work/normalized_weights.npz")["scale"]
ys=p["source__outputs"]; yg=p["answer__outputs"]
hs=p["source__state"]/s[None,None,:]
hg=p["answer__state"]
err=np.abs(yg-ys)
print("Output maximum:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((yg-ys)**2)))
print("Steps with any error >1e-4:",np.count_nonzero(np.any(err>1e-4,axis=-1)))
print("Automaton maximum mismatch:",
      np.max(np.abs(hg[:,:,:12]-hs[:,:,m["auto_original"]])))
for name,old in [("started",29),("first",34),("pulse64",32),("pulse98",24)]:
    print(name,"mismatch",np.max(np.abs(hg[:,:,m[name]]-hs[:,:,old])),
          "source occurrences",np.count_nonzero(hs[:,:,old]))
c64=hg[:,:,m["bits64"]]@np.exp2(np.arange(6))
c98=hg[:,:,m["bits98"]]@np.exp2(np.arange(7))
print("Counter64 representation mismatch:",
      np.max(np.abs(c64+64*hg[:,:,m["pulse64"]]-hs[:,:,4])))
print("Counter98 representation mismatch:",np.max(np.abs(c98-hs[:,:,10])))
print("Largest observed counter98:",np.max(hs[:,:,10]))
for name,plus,minus in [
    ("hold_first",[5,19],[38,15]),
    ("hold64",[43,2],[20,1]),
    ("hold98",[8,11],[14,23]),
    ("read",[30],[35])
]:
    ref=hs[:,:,plus].sum(axis=2)-hs[:,:,minus].sum(axis=2)
    print(name,"maximum mismatch",np.max(np.abs(hg[:,:,m[name]]/m["scale"]-ref)))
digital=hg[:,:,:29]
print("Digital distance from {0,1}:",
      np.max(np.minimum(np.abs(digital),np.abs(digital-1))))
with open("/work/pass1_summary.json","w") as f:
    json.dump(dict(max_error=float(err.max()),
                   per_output=err.max(axis=(0,1)).tolist(),
                   rms=float(np.sqrt(np.mean((yg-ys)**2)))),f,indent=2)

# Additional domain-boundary and deterministic-pattern input sequences, without evaluating either network.
T=4096
x=np.empty((8,T,3),dtype=np.float64)
rng=np.random.default_rng(14319)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,T,2))
x[:,:,2]=rng.choice([-1.,1.,0.,127/128,-127/128],size=(8,T))
for i,signs in enumerate([(1,1),(-1,1),(1,-1),(-1,-1)]):
    x[i,:,:2]=signs
    x[i,:,2]=np.where(np.arange(T)%2==0,1.,-1.)
patterns=np.array([[1,1],[-1,1],[1,-1],[-1,-1]],dtype=np.float64)
x[4,:,:2]=patterns[np.arange(T)%4]
x[5,:,:2]=patterns[(np.arange(T)//7)%4]
x[4,:,2]=(2*(np.arange(T)%128)-127)/128
x[5,:,2]=1.
x[6,:,2]=-1.
np.save("/work/stress_inputs.npy",x)
print("Saved eight additional 4096-step stress sequences.")
