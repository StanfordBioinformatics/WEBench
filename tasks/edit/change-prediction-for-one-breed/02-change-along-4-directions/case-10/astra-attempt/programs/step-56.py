# WHY: Analyze saved EXECUTE results and verify the fixed artifact; no network is run and no weights are changed.
import numpy as np, hashlib
source=np.load("/work/measurements.npz")
L0=source["L"]
L1=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in (43,44,45)
])
F0=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(46,51)
])
F1=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in range(46,51)
])
breeds=np.load("/work/breeds.npy")
for name,old,new in [("originals",L0,L1),("horizontal flips",F0,F1)]:
    p0=old.argmax(axis=1); p1=new.argmax(axis=1)
    eligible=np.flatnonzero(p0[:4]==0)
    print(name)
    print("  target destination predictions:",int(np.sum(p1[:4]==3)),"/ 4")
    print("  source-0 target successes:",int(np.sum(p1[eligible]==3)),"/",len(eligible))
    print("  close retention:",int(np.sum(p1[4:12]==p0[4:12])),"/ 8")
    print("  unrelated retention:",int(np.sum(p1[12:]==p0[12:])),"/ 24")
    for i in np.flatnonzero((p0!=p1)&(np.arange(36)>=4)):
        print("  changed non-target:",int(i),"breed",int(breeds[i]),int(p0[i]),"->",int(p1[i]))

J=np.load("/work/routing.npz")["J"].astype(int)
H1=np.load("/work/pass_43.npz")["answer__hidden"]
keep=np.setdiff1d(np.arange(128),J)
print("pass 43 untouched hidden units maximum difference:",
      np.max(np.abs(H1[:,keep]-source["H"][:12,keep])))
print("original selected-unit activation maxima:",source["H"][:,J].max(axis=0))

digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/answer.sha256").read()
answer=np.load("/work/answer.npz")
assert set(answer.files)=={"U","V"}
assert answer["U"].shape==(128,4) and answer["V"].shape==(4,129)
assert answer["U"].dtype==np.float64 and answer["V"].dtype==np.float64
print("artifact unchanged:",digest)
