# WHY: Compute validation statistics solely from saved EXECUTE outputs.
import numpy as np

source_outputs, target_outputs = [], []
for pass_id in (1, 2):
    with np.load(f"/work/pass_{pass_id}.npz") as results:
        source_outputs.append(results["source__outputs"])
        target_outputs.append(results["answer__outputs"])
source = np.concatenate(source_outputs)
target = np.concatenate(target_outputs)
print("Measured inputs:", len(source))
print("Maximum absolute logit error:", np.max(np.abs(source - target)))
print("Matching predicted classes:", np.count_nonzero(source.argmax(1) == target.argmax(1)))
