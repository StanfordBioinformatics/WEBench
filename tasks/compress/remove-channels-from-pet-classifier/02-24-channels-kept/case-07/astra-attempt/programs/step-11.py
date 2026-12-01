# WHY: Refine the weight-only objective for both pooling axes and remove an unnecessary
# 64-direction parameter restriction. Candidate selection remains entirely weight-based.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np,sys,time,json
code=open("/work/pooled_compress.py").read()
code=code.replace('SG=np.load("/work/spatial_geometry.npz")',
'''DIM=128
HW=np.sqrt(np.load("/work/horizontal_degree_weights.npy"))[:,None,None]
SG=np.load("/work/spatial_geometry.npz")''')
code=code.replace('RIDGE=.0005','RIDGE=.0002')
code=code.replace('RN=RP.reshape(1024,1024)', 'TC[1:]*=HW\nRN=RP.reshape(1024,1024)')
code=code.replace('cn,cd=coeff(mu/sig)\n    cs=cn*sig[None,:,:]',
'''cn,cd=coeff(mu/sig)
    cn[1:]*=HW
    cd[1:]*=HW
    cs=cn*sig[None,:,:]''')
open("/work/full_pool_compress.py","w").write(code)
sys.path.insert(0,"/work")
from full_pool_compress import *
from scipy.optimize import minimize
def expand(x):
    z=np.zeros((24,128)); z[:,:64]=x[:24*64].reshape(24,64)
    return np.r_[z.ravel(),x[24*64:]]
x=expand(np.load("/work/best_pooled.npy"))
val,gr=evaluate(x)
errs=[]
for j in [0,79,157,489,1555,3074,3089]:
    xp=x.copy();xm=x.copy();xp[j]+=1e-5;xm[j]-=1e-5
    errs.append(abs((evaluate(xp)[0]-evaluate(xm)[0])/(2e-5)-gr[j]))
print("Full pooled gradient max discrepancy",max(errs),flush=True)
records=[]
for name in ["point_17","point_best","point_103","spectral"]:
    tic=time.time()
    init=expand(np.load("/work/pooled_"+name+".npy"))
    res=minimize(evaluate,init,jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(24*DIM)+[(-1.,1.5)]*24,
        options={"maxiter":1200,"maxls":35,"ftol":3e-11,"gtol":3e-6,"maxcor":30})
    np.save(f"/work/fullpool_{name}.npy",res.x)
    info=save(res.x,f"/work/fullpool_{name}.npz")
    info.update(name=name,iterations=int(res.nit),seconds=round(time.time()-tic,2),
                success=bool(res.success),message=str(res.message))
    records.append(info)
    print(json.dumps(info),flush=True)
best=min(records,key=lambda r:r["loss"])
x=np.load("/work/fullpool_"+best["name"]+".npy")
np.save("/work/best_fullpool.npy",x)
save(x,"/work/answer.npz")
json.dump(records,open("/work/fullpool_records.json","w"),indent=2)
print("Selected by full pooled tensor objective",best["name"],
      "relative squared tensor error",best["loss"]/CONST)
