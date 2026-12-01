# WHY: Analyze saved measurements and create evaluation-only image transformations; no network is run and no weights are changed.
import numpy as np, json
from scipy.ndimage import map_coordinates, gaussian_filter
src=np.load("/work/pass_32.npz")
mu,lv,dec=(src["source__"+k] for k in ["mean","logvar","decoded"])
x=np.load("/work/cal_perturbed.npy")
base=np.sum((x-dec)**2,axis=1)
records=[]
for p,name in [(33,"mixed_r1"),(34,"aug_r1"),(35,"aug_r4"),(36,"local_r1")]:
    f=np.load(f"/work/pass_{p}.npz")
    ms,ls,ds=(f[name+"__"+k] for k in ["mean","logvar","decoded"])
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    delta=np.sum((x-ds)**2,axis=1)-base
    r={"name":name,"pass":p,"mean_K":float(kl.mean()),"max_K":float(kl.max()),
       "mean_upper":float(kl.mean()+1.96*kl.std(ddof=1)/4),
       "decoded_relative_change":float(delta.mean()/base.mean()),
       "decoded_upper":float((delta.mean()+1.96*delta.std(ddof=1)/4)/base.mean())}
    records.append(r)
    print(r)
json.dump(records,open("/work/perturbed_comparison.json","w"))
orig=np.load("/work/cal.npy").reshape(16,8,8)
rng=np.random.default_rng(42917)
yy,xx=np.mgrid[0:8,0:8]
affine=[]; elastic=[]
for i,img in enumerate(orig):
    theta=rng.uniform(-.20,.20)
    sx,sy=rng.uniform(.85,1.15,size=2)
    dx,dy=rng.uniform(-.35,.35,size=2)
    cy=yy-3.5-dy; cx=xx-3.5-dx
    yq=(np.cos(theta)*cy+np.sin(theta)*cx)/sy+3.5
    xq=(-np.sin(theta)*cy+np.cos(theta)*cx)/sx+3.5
    im=map_coordinates(img,[yq,xq],order=1,mode="constant",cval=0)
    im=np.clip(1.08*im,0,1)**rng.uniform(.8,1.2)
    im[:,0]=0
    affine.append(np.round(16*im)/16)
    fy=gaussian_filter(rng.normal(size=(8,8)),1.0)
    fx=gaussian_filter(rng.normal(size=(8,8)),1.0)
    fy*=.35/max(fy.std(),1e-12)
    fx*=.30/max(fx.std(),1e-12)
    im=map_coordinates(img,[yy+fy,xx+fx],order=1,mode="constant",cval=0)
    im=np.clip(1.12*im,0,1)**rng.uniform(.75,1.25)
    im[:,0]=0
    elastic.append(np.round(16*im)/16)
np.save("/work/cal_affine.npy",np.array(affine).reshape(16,64))
np.save("/work/cal_elastic.npy",np.array(elastic).reshape(16,64))
print("Evaluation-only robustness sets saved.")
