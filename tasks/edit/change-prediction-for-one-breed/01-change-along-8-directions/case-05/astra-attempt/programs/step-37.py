# WHY: Summarize existing EXECUTE results and prepare augmentation-retention batches; no network computation or fitting.
import numpy as np
src=np.load("/work/source_measurements.npz")
allm=np.load("/work/all_measurements.npz")
screen_ids=np.load("/work/screen_ids.npy")
specs=[
    ("full_t50_g1",13,23,27,28),
    ("full_t75_g2",16,25,29,30),
    ("class_orthogonal_t50_g1",19,24,31,32)]
for name,screenp,targetp,pa,pb in specs:
    screen=np.load(f"/work/pass_{screenp}.npz")[name+"__outputs"]
    targ=np.load(f"/work/pass_{targetp}.npz")[name+"__outputs"]
    unrel=np.concatenate([
        np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in (pa,pb)])
    oi=np.load("/work/target_aug_measurement_indices.npy")
    oldt=np.concatenate([src["O"][:4],allm["O"][oi]])
    newt=np.concatenate([screen[:4],targ])
    eligible=oldt.argmax(1)==2
    close_match=screen[4:12].argmax(1)==src["O"][4:12].argmax(1)
    unrelated_match=unrel.argmax(1)==src["O"][12:].argmax(1)
    print(name,"conditional target",np.sum(newt.argmax(1)[eligible]==3),"/",eligible.sum(),
          "all target views to 3",np.sum(newt.argmax(1)==3),"/",len(newt),
          "close",close_match.sum(),"/8",
          "unrelated",unrelated_match.sum(),"/24")
    print("Unrelated changed breed",src["breeds"][12:][~unrelated_match])
augX=np.concatenate([np.load(f"/work/summary_aug_{i}.npy") for i in range(7)])
augids=np.load("/work/summary_aug_ids.npy")
keep=augids>=4
Xret=augX[keep]
np.save("/work/retention_aug_measurement_indices.npy",36+np.flatnonzero(keep))
for k in range(6):
    np.save(f"/work/retention_aug_{k}.npy",Xret[k*16:(k+1)*16])
print("Prepared six 16-image retention batches.")
