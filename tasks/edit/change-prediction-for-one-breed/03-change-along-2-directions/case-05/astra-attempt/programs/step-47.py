# WHY: Compare saved EXECUTE outputs and verify the frozen file; no network is run and no weights are changed.
import numpy as np, hashlib
S=np.load("/work/all_measurements.npz")
orig=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in range(21,25)])
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in range(25,41)])
Y1=np.r_[orig,aug]
p0=S["Y"].argmax(1); p1=Y1.argmax(1); B=S["B"]
assert len(p0)==len(p1)==288
for label,sl in [("Original photographs",np.arange(36)),
                 ("Originals plus fixed augmentations",np.arange(288))]:
    target=sl[(B[sl]==10)&(p0[sl]==2)]
    close=sl[np.isin(B[sl],[8,9,11])]
    unrelated=sl[~np.isin(B[sl],[8,9,10,11])]
    print(label)
    print("  source-output-2 Pug -> 3:",np.sum(p1[target]==3),"/",len(target))
    print("  close retained:",np.sum(p1[close]==p0[close]),"/",len(close))
    print("  unrelated retained:",np.sum(p1[unrelated]==p0[unrelated]),"/",len(unrelated))
    print("  changes by breed:",{int(b):int(np.sum(p1[sl[B[sl]==b]]!=p0[sl[B[sl]==b]])) for b in np.unique(B[sl])})
print("Original Pug predictions:",p0[:4],"->",p1[:4])
A=np.load("/work/answer.npz")
assert A.files==["U","V"]
assert A["U"].shape==(128,2) and A["V"].shape==(2,129)
assert A["U"].dtype==A["V"].dtype==np.dtype("float64")
change=A["U"]@A["V"]
print("Changed head rows:",np.flatnonzero(np.any(change!=0,axis=1)))
print("Rank:",np.linalg.matrix_rank(change))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("SHA256:",sha)
assert sha=="6173c94027870cbcd968152046ab7e9ea339d97921056cfc269d5f6cca1b31bf"
print("Frozen-file verification passed.")
