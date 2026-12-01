# WHY: Compare saved EXECUTE outputs and verify the frozen submission; no network computation or fitting.
import numpy as np, hashlib, json
source = np.load("/work/source_records.npz")["outputs"].reshape(10,36,4)
edited = np.concatenate([
    np.load(f"/work/pass_{i}.npz")["answer__outputs"]
    for i in range(25,49)
]).reshape(10,36,4)
p0 = source.argmax(axis=2)
p1 = edited.argmax(axis=2)
eligible = p0[:,:4] == 2
report = {
    "original_eligible_target_success": [
        int(np.sum((p1[0,:4] == 3) & eligible[0])), int(eligible[0].sum())],
    "original_close_retention": [int(np.sum(p0[0,4:12]==p1[0,4:12])),8],
    "original_unrelated_retention": [int(np.sum(p0[0,12:]==p1[0,12:])),24],
    "ten_view_eligible_target_success": [
        int(np.sum((p1[:,:4] == 3) & eligible)),int(eligible.sum())],
    "ten_view_close_retention": [int(np.sum(p0[:,4:12]==p1[:,4:12])),80],
    "ten_view_unrelated_retention": [int(np.sum(p0[:,12:]==p1[:,12:])),240],
    "ten_view_target_destination_total": [int(np.sum(p1[:,:4]==3)),40]
}
print(json.dumps(report,indent=2))
breed = np.load("/work/example_info.npz")["breed"].astype(int)
print("Changed views per non-target breed:")
for b in sorted(set(breed)-{10}):
    m=breed==b
    print(b, int(np.sum(p0[:,m]!=p1[:,m])), "/", int(10*m.sum()))
z = np.load("/work/answer.npz")
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,1) and z["V"].shape==(1,129)
assert z["U"].dtype==np.float64 and z["V"].dtype==np.float64
assert all(np.isfinite(z[k]).all() and np.max(np.abs(z[k])) <= 1e6 for k in z.files)
sha = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha == "d8094559fb4c31f8a8d58c63afd0be311762939ce02eb4e3bfc6fad7bdcd86ec"
print("Frozen answer hash verified:",sha)
with open("/work/diagnostic_report.json","w") as f:
    json.dump(report,f,indent=2)
