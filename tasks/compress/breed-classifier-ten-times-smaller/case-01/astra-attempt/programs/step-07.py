# WHY: Run the weight-tensor compression builder; no network inference is performed.
import sys, time
sys.path.insert(0,"/work")
from compress import build
t=time.time()
build("/work/answer.npz")
print("Build seconds:",round(time.time()-t,2))
