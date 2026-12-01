# WHY: Build bias-shift diagnostic networks and fixed synthetic probes to measure preactivation sign margins through EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(816)
base={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        a={k:v.copy() for k,v in base.items()}
        for n in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
            a[n]=np.array(W[p+"_"+n],copy=True)
        a[layer+"_b"]+=64.
        a["fc2_w"]=np.zeros((16,128),dtype=np.float64)
        a["fc2_b"]=np.zeros(16,dtype=np.float64)
        np.savez("/work/diag_"+p+"_"+layer+".npz",**a)
ims=[]
yy,xx=np.mgrid[:64,:64]
for j in range(32):
    if j<16:
        sigma=[.5,1.,2.,4.,8.,12.,2.,4.][j%8]
        z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma),mode="reflect")
        z=z/(z.std()+1e-12)*[.35,.7,1.1,1.5][j%4]
        z+=rng.uniform(-.6,.6,(3,1,1))
    elif j<24:
        z=np.zeros((3,64,64))
        for k in range(7):
            angle=rng.uniform(0,2*np.pi)
            freq=rng.uniform(.015,.3)
            wave=np.sin(2*np.pi*freq*(xx*np.cos(angle)+yy*np.sin(angle))+rng.uniform(0,2*np.pi))
            z+=rng.normal(size=(3,1,1))*wave[None]/np.sqrt(7)
    else:
        pts=rng.uniform(0,64,(12,2))
        dist=(yy[None]-pts[:,0,None,None])**2+(xx[None]-pts[:,1,None,None])**2
        ids=dist.argmin(0)
        colors=rng.uniform(-1.8,1.8,(12,3))
        z=colors[ids].transpose(2,0,1)
        z=gaussian_filter(z,sigma=(0,[.5,1,2,3][j%4],[.5,1,2,3][j%4]))
        z+=rng.normal(scale=.08,size=z.shape)
    ims.append(np.clip(z,-2,2))
ims=np.asarray(ims,dtype=np.float64)
np.save("/work/sign_probes.npy",ims)
for j in range(8):
    np.save(f"/work/sign_probes_{j}.npy",ims[4*j:4*j+4])
print("Wrote four diagnostic networks and eight batches of four fixed probes.")
