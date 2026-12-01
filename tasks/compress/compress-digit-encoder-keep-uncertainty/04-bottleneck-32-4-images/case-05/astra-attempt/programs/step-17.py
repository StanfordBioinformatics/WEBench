# WHY: Analyze EXECUTE results only; prepare transformed calibration inputs
# for further EXECUTE comparisons. No network is run in this block.
import numpy as np,json
from pathlib import Path
catalog=json.load(open("/work/catalog.json"))
returned={}
for i in range(1,14):
    z=np.load(f"/work/pass_{i}.npz")
    for k in z.files:
        returned[k]=z[k]
print("Example result keys",list(returned)[:5])
T=returned["source__outputs"]
X=np.load("/work/cal.npy")
RT=np.sum((X-returned["source__decoded"])**2,axis=1)
print("Source log variances:\n",np.round(T[:,8:],3))
print("Source deterministic reconstruction errors",RT)
def kl(Y):
    mt,lt=T[:,:8],T[:,8:]
    ms,ls=Y[:,:8],Y[:,8:]
    return np.sum(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+(ls-lt),axis=1)/16
summary=[]
for item in catalog:
    name=Path(item["path"]).stem
    Y=returned[name+"__outputs"]
    kval=kl(Y)
    RS=np.sum((X-returned[name+"__decoded"])**2,axis=1)
    row=dict(item,K_mean=float(kval.mean()),K_max=float(kval.max()),
             K=kval.tolist(),det_rec_delta=float((RS-RT).mean()/RT.mean()),
             mu_rmse=float(np.sqrt(np.mean((Y[:,:8]-T[:,:8])**2))),
             logvar_rmse=float(np.sqrt(np.mean((Y[:,8:]-T[:,8:])**2))))
    summary.append(row)
for row in sorted(summary,key=lambda r:r["K_mean"]):
    print(f'{row["id"]:2d} {Path(row["path"]).stem:31s} '
          f'K={np.round(row["K"],5)} mean={row["K_mean"]:.5f} '
          f'muRMSE={row["mu_rmse"]:.5f} detRec={row["det_rec_delta"]:+.5f}')
json.dump(summary,open("/work/cal_comparison.json","w"),indent=2)
np.savez("/work/cal_returns.npz",**returned)

images=X.reshape(4,8,8)
variants=[]
labels=[]
for axis,sign,name in [(2,-1,"left"),(2,1,"right"),(1,-1,"up"),(1,1,"down")]:
    shifted=np.roll(images,sign,axis=axis)
    edge=[slice(None)]*3
    edge[axis]=0 if sign==1 else -1
    shifted[tuple(edge)]=0
    # Quarter-pixel displacement, quantized back to the supplied pixel scale.
    arr=np.rint(np.clip(.75*images+.25*shifted,0,1)*16)/16
    variants.append(arr.reshape(4,64)); labels.append(name)
for scale,name in [(.85,"dim"),(1.15,"bright")]:
    variants.append((np.rint(np.clip(scale*images,0,1)*16)/16).reshape(4,64))
    labels.append(name)
for name,arr in zip(labels,variants):
    np.save(f"/work/stress_{name}.npy",arr)
np.save("/work/stress_all.npy",np.vstack(variants))
json.dump(labels,open("/work/stress_labels.json","w"))
print("Prepared stress variants:",labels)
