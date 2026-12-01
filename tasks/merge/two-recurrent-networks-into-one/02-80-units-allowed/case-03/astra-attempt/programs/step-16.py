# WHY: Summarize saved EXECUTE measurements and verify exact weight preservation; do not modify or fit the candidate.
import numpy as np
import json
ys=[]; preds=[]
for k in range(2,10):
    p=np.load(f"/work/pass_{k}.npz")
    ys.append(p["B__outputs"])
    preds.append(p["answer__outputs"][:,:,4:])
y=np.concatenate(ys); pred=np.concatenate(preds)
report={}
for label,sl in [("E_B",slice(None)),("F_B",slice(192,None))]:
    ref=y[:,sl,:]; est=pred[:,sl,:]
    num=((est-ref)**2).sum(axis=(1,2))
    den=((ref-ref.mean(axis=(0,1)))**2).sum(axis=(1,2))
    ratio=num.mean()/den.mean()
    se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
    value=float(np.sqrt(ratio))
    upper=float(np.sqrt(max(0,ratio+1.96*se)))
    report[label]={"NRMSE":value,"95pct_upper":upper}
    print(label,report[label],"maximum absolute error",float(np.max(np.abs(est-ref))))
a=dict(np.load("/work/answer.npz"))
for g in range(3):
    for key in ["W_ih","W_hh","b_ih","b_hh"]:
        kept=a[key][g*80:g*80+64]
        if key=="W_hh":
            assert np.all(kept[:,64:]==0)
            kept=kept[:,:64]
        assert np.array_equal(kept,W["A_"+key][g*64:(g+1)*64])
assert np.array_equal(a["V"][:4,:64],W["A_V"])
assert np.all(a["V"][:4,64:]==0)
assert np.array_equal(a["c"][:4],W["A_c"])
for key,val in a.items():
    assert val.dtype==np.float64
    assert np.isfinite(val).all() and np.max(np.abs(val))<=1e8
print("A subsystem and readout: exactly preserved.")
print("All tensors: float64, finite, within magnitude limit.")
print("Measured B on",len(y),"independent sequences; pass 1 measured exact A agreement on 4.")
with open("/work/validation_report.json","w") as f:
    json.dump(report,f,indent=2)
