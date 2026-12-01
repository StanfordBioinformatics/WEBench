# WHY: Write the selected weight-only reconstruction and verify its tensor properties.
import sys,numpy as np
sys.path.insert(0,"/work")
from reconstruct import repair,D
lost=D["lost_units"].astype(int)
active=np.array([1,2,3,5,6,7,8,9,11,12])
rows,biases=repair(active,lost,norm=True,anchor=False,projection=True,meanmode="ensemble")
rows=np.asarray(rows,dtype=np.float64)
biases=np.asarray(biases,dtype=np.float64)
assert rows.shape==(4,320) and biases.shape==(4,)
assert np.isfinite(rows).all() and np.isfinite(biases).all()
np.savez("/work/answer.npz",W2_rows=rows,b2_rows=biases)
with np.load("/work/answer.npz") as out:
    assert set(out.files)=={"W2_rows","b2_rows"}
    assert all(out[k].dtype==np.float64 for k in out.files)
print("unit order:",lost)
print("row norms:",np.linalg.norm(rows,axis=1))
print("row means:",rows.mean(1))
print("biases:",biases)
print("Saved /work/answer.npz")
