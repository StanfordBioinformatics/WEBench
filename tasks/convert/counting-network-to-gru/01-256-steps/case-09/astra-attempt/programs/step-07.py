# WHY: Compare recorded EXECUTE results only; no network evaluation or fitting.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Keys:",p.files)
e=p["answer__outputs"]-p["source__outputs"]
print("Maximum absolute error:",np.max(np.abs(e)))
print("Per output:",np.max(np.abs(e),axis=(0,1)))
print("Per sequence:",np.max(np.abs(e),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(e*e)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2)))
s=np.load("/work/normalized_source.npz")["scales"]
src=p["source__state"]/s
gru=p["answer__state"]
design=json.load(open("/work/design.json"))
for j,i in design["automaton"].items():
    print("Boolean state",j,"maximum error",np.max(np.abs(src[:,:,int(j)]-gru[:,:,i])))
print("First counter pulse error:",np.max(np.abs(src[:,:,45]-gru[:,:,design["pulse"]])))
print("First counter value error:",np.max(np.abs(src[:,:,39]-gru[:,:,design["count"]]/design["counter_scale"])))
print("Source slow pulse maximum:",np.max(src[:,:,7]))
