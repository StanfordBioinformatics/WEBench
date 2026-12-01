# WHY: Analyze already-returned EXECUTE outputs; no network execution or fitting is performed.
import numpy as np
r = np.load('/work/pass_1.npz')
print("Saved result keys:", r.files)
candidate = r['answer__outputs']
for name, sl in [('A', slice(0,8)), ('B', slice(8,14))]:
    source = r[name+'__outputs']
    merged = candidate[:,sl]
    print(name, "maximum absolute logit error:", float(np.max(np.abs(source-merged))))
    print(name, "prediction agreements:",
          int(np.sum(np.argmax(source,axis=1) == np.argmax(merged,axis=1))),
          "/", len(source))
