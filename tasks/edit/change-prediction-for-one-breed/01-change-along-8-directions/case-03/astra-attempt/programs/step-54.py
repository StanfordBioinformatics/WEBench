# WHY: Compare already-returned source/candidate outputs and validate the submitted weight edit algebraically.
import numpy as np, hashlib
src=np.load("/work/all_measurements.npz")
cand=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                     for i in range(25,49)])
p0=src["L"].argmax(1)
p1=cand.argmax(1)
breeds=src["breeds"]
ids=src["ids"]
for name,mask in [
    ("Target, source prediction 2",(breeds==11)&(p0==2)),
    ("All target views",breeds==11),
    ("Close retention",np.isin(breeds,[8,9,10])),
    ("Unrelated retention",~np.isin(breeds,[8,9,10,11]))]:
    success=(p1==1) if "Target" in name or "target" in name else (p1==p0)
    print(name,int(success[mask].sum()),"/",int(mask.sum()))
print("Original examples:")
for name,inds in [("target",np.arange(4)),("close",np.arange(4,12)),
                  ("unrelated",np.arange(12,36))]:
    good=(p1[inds]==1) if name=="target" else (p1[inds]==p0[inds])
    print(name,int(good.sum()),"/",len(inds))
print("Changes by breed, all ten fixed views:")
for breed in range(16):
    mask=breeds==breed
    print(breed,int(np.sum(p0[mask]!=p1[mask])),"/",int(mask.sum()))
print("Target output counts by original photo:")
for i in range(4):
    print(i,np.bincount(p1[ids==i],minlength=4))
f=np.load("/work/answer.npz")
U=f["U"]; V=f["V"]; delta=U@V
assert f.files==["U","V"]
assert U.shape==(128,8) and V.shape==(8,129)
assert U.dtype==V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.max(np.abs(U)),np.max(np.abs(V)))<=1e6
print("Edit rank",np.linalg.matrix_rank(delta))
print("Changed rows",np.flatnonzero(np.any(delta!=0,axis=1)))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
