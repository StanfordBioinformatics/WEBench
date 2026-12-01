# WHY: Compare recorded outputs of already-built candidates; no network evaluation or weight fitting.
import numpy as np
m=np.load("/work/all_measurements.npz")
original=np.load("/work/source_measurements.npz")
ret_idx=np.load("/work/retention_aug_measurement_indices.npy")
targ_idx=np.load("/work/target_aug_measurement_indices.npy")
specs=[
    ("full_t50_g1",13,23,27,28,33),
    ("full_t75_g2",16,25,29,30,39),
    ("class_orthogonal_t50_g1",19,24,31,32,45)]
for name,sp,tp,ua,ub,retstart in specs:
    O=np.empty_like(m["O"])
    screen=np.load(f"/work/pass_{sp}.npz")[name+"__outputs"]
    O[:12]=screen[:12]
    O[12:36]=np.concatenate([
        np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in (ua,ub)])
    O[targ_idx]=np.load(f"/work/pass_{tp}.npz")[name+"__outputs"]
    O[ret_idx]=np.concatenate([
        np.load(f"/work/pass_{p}.npz")[name+"__outputs"]
        for p in range(retstart,retstart+6)])
    old=m["O"].argmax(1)
    new=O.argmax(1)
    target=(m["breeds"]==10)&(old==2)
    close=np.isin(m["breeds"],[8,9,11])
    unrelated=~np.isin(m["breeds"],[8,9,10,11])
    print("\n",name)
    print("target conditional",sum(new[target]==3),"/",sum(target))
    print("close retention",sum(new[close]==old[close]),"/",sum(close))
    print("unrelated retention",sum(new[unrelated]==old[unrelated]),"/",sum(unrelated))
    for b in range(16):
        if b==10: continue
        ix=(m["breeds"]==b)&(new!=old)
        if ix.any():
            print("changed breed",b,"photo indices",m["ids"][ix].tolist(),
                  "source",old[ix].tolist(),"edited",new[ix].tolist())
    np.savez("/work/comparison_"+name+".npz",outputs=O)
