# WHY: Compare already-built candidates using EXECUTE results, and create fixed
# test-only image variations. No network is evaluated and no weights are fitted.
import numpy as np, json
from scipy.ndimage import map_coordinates
manifest = json.load(open("/work/manifest.json"))
X = np.load("/work/cal.npy")
src = np.load("/work/pass_1.npz")
T = src["source__outputs"]
decT = src["source__decoded"]
baseerr = np.sum((X-decT)**2,axis=1)
print("Source logvar range/mean:", T[:,8:].min(), T[:,8:].mean(), T[:,8:].max())
print("Source mean-latent reconstruction MSE sum:", baseerr.mean())
rows=[]
for i, rec in enumerate(manifest, start=2):
    p = np.load(f"/work/pass_{i}.npz")
    S = p[rec["name"]+"__outputs"]
    DS = p[rec["name"]+"__decoded"]
    mt,lt = T[:,:8],T[:,8:]
    ms,ls = S[:,:8],S[:,8:]
    diff = lt-ls
    K = np.sum(np.expm1(diff)-diff+(ms-mt)**2*np.exp(-ls),axis=1)/16
    latent_sq = np.sum((ms-mt)**2+(np.exp(ls/2)-np.exp(lt/2))**2,axis=1)
    recon_delta=np.sum((X-DS)**2,axis=1)-baseerr
    r=dict(name=rec["name"], mean_K=float(K.mean()), max_K=float(K.max()),
           q95_K=float(np.quantile(K,.95)),
           decoded_delta_ratio=float(recon_delta.mean()/baseerr.mean()),
           decoded_delta_upper=float((recon_delta.mean()+1.96*recon_delta.std(ddof=1)/4)/baseerr.mean()),
           latent_squared_distance=float(latent_sq.mean()))
    rows.append(r)
    print(f'{rec["name"]:37s} Kmean {K.mean():.6f} Kmax {K.max():.6f}'
          f'  decoded_delta {r["decoded_delta_ratio"]:+.4%}'
          f'  upper {r["decoded_delta_upper"]:+.4%}'
          f'  latent_sq {latent_sq.mean():.6f}')
json.dump(rows,open("/work/cal_comparison.json","w"),indent=2)
# Fixed coordinate transformations, solely for EXECUTE comparisons.
yy,xx=np.mgrid[0:8,0:8].astype(float)
aug1=[]; aug2=[]
for i,img in enumerate(X.reshape(-1,8,8)):
    angle=np.deg2rad(8 if i%2==0 else -8)
    scale=[.92,1.08,1.0,1.0][i%4]
    dy,dx=[(.25,0),(-.25,0),(0,.25),(0,-.25)][i%4]
    cy=(yy-3.5-dy)/scale
    cx=(xx-3.5-dx)/scale
    sy=np.cos(angle)*cy+np.sin(angle)*cx+3.5
    sx=-np.sin(angle)*cy+np.cos(angle)*cx+3.5
    z1=map_coordinates(img,[sy,sx],order=1,mode="constant",cval=0)
    phase=(i%4)*np.pi/2
    sy2=yy+.35*np.sin(2*np.pi*xx/8+phase)
    sx2=xx+.35*np.sin(2*np.pi*yy/8-phase)
    z2=map_coordinates(img,[sy2,sx2],order=1,mode="constant",cval=0)
    aug1.append(np.round(np.clip(z1,0,1)*16)/16)
    aug2.append(np.round(np.clip(z2,0,1)*16)/16)
np.save("/work/affine_probes.npy",np.asarray(aug1).reshape(16,64))
np.save("/work/warp_probes.npy",np.asarray(aug2).reshape(16,64))
print("Saved two fixed 16-image robustness sets.")
