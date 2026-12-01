# WHY: Summarize stored EXECUTE results only; do not run networks or alter weights.
import numpy as np

sources, targets = [], []
for number in (1, 2):
    with np.load(f"/work/pass_{number}.npz") as results:
        sources.append(results["source__outputs"].copy())
        targets.append(results["answer__outputs"].copy())

source = np.concatenate(sources)
target = np.concatenate(targets)
assert np.isfinite(target).all()
error = np.max(np.abs(source - target))
agreements = np.count_nonzero(source.argmax(axis=1) == target.argmax(axis=1))
print("EXECUTE passes 1–2:")
print("Inputs tested:", len(source))
print("Maximum absolute logit error:", error)
print(f"Class agreement: {agreements}/{len(source)}")
