# WHY: Diagnose the already-built candidate from EXECUTE results only; no weights are changed.
import numpy as np,json
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ref=np.load("/work/pass_2.npz")
cand=np.load("/work/pass_4.npz")
meta=json.load(open("/work/packed_balance.json"))
for group,p in enumerate(["A","B"]):
    c=np.array(meta[p]["conv6"])
    h=np.array(meta[p]["fc1"])
    missing_c=np.setdiff1d(np.arange(128),c)
    missing_h=np.setdiff1d(np.arange(128),h)
    print("\n",p)
    a=cand["packed_balance__pooled"][:,group*64:(group+1)*64]
    b=ref[p+"__pooled"][:,c]
    print("Copied pooled max error",np.max(np.abs(a-b)))
    a=cand["packed_balance__fc1"][:,group*64:(group+1)*64]
    b=ref[p+"__fc1"][:,h]
    print("fc1 retained max/RMS difference",np.max(np.abs(a-b)),np.sqrt(np.mean((a-b)**2)))
    a=cand["packed_balance__outputs"][:,group*8:(group+1)*8]
    b=ref[p+"__outputs"]
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    print("Centered logit max/RMS difference",np.max(np.abs(a-b)),np.sqrt(np.mean((a-b)**2)))
    print("candidate/source predictions",a.argmax(1),b.argmax(1))
    print("max omitted pooled by image",ref[p+"__pooled"][:,missing_c].max(1))
    print("max omitted fc1 by image",ref[p+"__fc1"][:,missing_h].max(1))
    print("omitted pooled with max>.1",[(int(i),round(float(ref[p+"__pooled"][:,i].max()),4)) for i in missing_c if ref[p+"__pooled"][:,i].max()>.1])
