# WHY: Analyze the completed EXECUTE comparison without modifying or fitting any weights.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Saved result keys:", results.files)
    merged = results["answer__outputs"]
    for head, start in (("A", 0), ("B", 7)):
        source = results[head+"__outputs"]
        candidate = merged[:, start:start+7]
        error = np.abs(source.astype(np.float64) - candidate.astype(np.float64))
        agreement = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
        print(head, "maximum absolute logit error:", error.max(),
              "prediction agreement:", int(agreement.sum()), "/", len(agreement))
