# WHY: Prepare unchanged calibration inputs for EXECUTE; no network evaluation or fitting.
import numpy as np, json
for k in range(21):
    np.save(f"/work/eval_{k:02d}.npy",W["calibration"][16+16*k:32+16*k])
manifest={"initial_source":1,"initial_candidates":{"a12":2,"b12":3,"a11":4},
          "comparison_batches":list(range(4)),"validation_batches":list(range(4,21))}
with open("/work/eval_manifest.json","w") as f:
    json.dump(manifest,f)
print("Prepared 21 disjoint batches of 16 calibration vectors.")
