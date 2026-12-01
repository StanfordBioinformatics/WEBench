# WHY: Optimize and select candidates using only the stated weight-tensor objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from spatial_decompose import SpatialDecomposition
m=SpatialDecomposition(degree=20,local_fraction=.25)
records=[]
for name in ["cluster1","pairs"]:
    z=np.load("/work/free_"+name+"_z.npy")
    started=time.time()
    result=minimize(m.evaluate,z,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*3584+[(-1.25,2.5)]*28,
                    options={"maxiter":1600,"ftol":2e-11,"gtol":2e-6,"maxcor":25})
    loss,errors=m.save(result.x,"/work/spatial_"+name+".npz")
    np.save("/work/spatial_"+name+"_z.npy",result.x)
    print(name,"iterations",result.nit,"seconds",round(time.time()-started,1),
          "tensor loss",loss,"geometry errors",errors,
          "threshold range",result.x[3584:].min(),result.x[3584:].max(),
          "gradient max",np.max(np.abs(result.jac)),flush=True)
    records.append((loss,name))
loss,name=min(records)
z=np.load("/work/spatial_"+name+"_z.npy")
m.save(z,"/work/answer.npz")
np.save("/work/answer_z.npy",z)
open("/work/chosen_design.txt","w").write("spatial_"+name)
print("Chosen solely by weight-tensor objective:",name,loss)
