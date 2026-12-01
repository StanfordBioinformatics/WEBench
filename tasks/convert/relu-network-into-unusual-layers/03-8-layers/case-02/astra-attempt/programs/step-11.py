# WHY: Compare saved EXECUTE outputs only; no network is run and no weights are changed.
import numpy as np
max_abs = 0.0
max_relative = 0.0
points = 0
for k in range(1,6):
    P = np.load(f"/work/pass_{k}.npz")
    print("Pass",k,"saved keys:",P.files)
    s = P["source__outputs"]
    t = P["answer__outputs"]
    err = np.abs(t-s)
    rel = err/np.maximum(1.0,np.abs(s))
    print("  points:",s.shape[0],"max absolute error:",err.max(),
          "max gate-normalized error:",rel.max())
    max_abs = max(max_abs,float(err.max()))
    max_relative = max(max_relative,float(rel.max()))
    points += s.shape[0]
    assert np.all(rel <= 1e-5)
print("TOTAL:",points,"points;",
      "maximum absolute error:",max_abs,
      "maximum gate-normalized error:",max_relative)
