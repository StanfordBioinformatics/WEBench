# WHY: Summarize recorded EXECUTE results and verify submission integrity without evaluating a network.
import numpy as np, hashlib
s=np.load("/work/source_measurements.npz")
runs=[np.load(f"/work/pass_{i}.npz") for i in range(27,32)]
a=np.concatenate([r["source__outputs"] for r in runs])
b=np.concatenate([r["answer__outputs"] for r in runs])
p0=a.argmax(axis=1); p1=b.argmax(axis=1)
breed=s["breed"]
target=(breed==9)&(p0==2)
close=np.isin(breed,[8,10,11])
unrelated=~np.isin(breed,[8,9,10,11])
print("Flipped target success:",np.sum(p1[target]==1),"/",np.sum(target))
print("Flipped close retention:",np.sum(p1[close]==p0[close]),"/",np.sum(close))
print("Flipped unrelated retention:",np.sum(p1[unrelated]==p0[unrelated]),"/",np.sum(unrelated))
print("Non-target changes:",[(int(i),int(breed[i]),int(p0[i]),int(p1[i]))
                             for i in np.where((p0!=p1)&(breed!=9))[0]])
answer=np.load("/work/answer.npz")
assert set(answer.files)=={"U","V"}
assert answer["U"].shape==(128,2) and answer["V"].shape==(2,129)
for k in ["U","V"]:
    assert answer[k].dtype==np.float64
    assert np.isfinite(answer[k]).all()
    assert np.abs(answer[k]).max()<=1e6
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/answer.sha256").read()
print("Submission unchanged; local schema checks passed.")
