# WHY: Prebuild fixed procedural probes, independent of network outputs, for EXECUTE-only evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(41973)
probes=[]; meta=[]
palettes=np.array([
 [[.12,.10,.08],[.64,.44,.23],[.88,.77,.55]],
 [[.10,.10,.11],[.42,.44,.46],[.78,.79,.80]],
 [[.16,.13,.11],[.78,.75,.68],[.97,.96,.93]],
 [[.08,.07,.06],[.42,.25,.13],[.72,.53,.31]],
 [[.14,.22,.10],[.40,.47,.26],[.72,.69,.48]],
 [[.13,.10,.09],[.56,.39,.32],[.86,.74,.65]],
 [[.07,.07,.07],[.22,.22,.23],[.46,.47,.48]],
 [[.25,.28,.30],[.63,.68,.71],[.91,.92,.92]],
])
yy,xx=np.mgrid[:64,:64]
for family in range(4):
    for n in range(32):
        pal=palettes[n%8]
        if family==0:
            # Correlated, colour-linked random fields with several spatial scales.
            sig=[.5,1.5,3,6][n//8]
            t=gaussian_filter(rng.normal(size=(64,64)),sig)
            t=t/(t.std()+1e-9)
            t=np.clip(.5+.23*t,0,1)
        elif family==1:
            # Layered natural-texture-like fields.
            t=np.zeros((64,64))
            for sig,amp in [(1,.2),(2,.3),(4,.4),(8,.6),(16,.6)]:
                a=gaussian_filter(rng.normal(size=(64,64)),sig)
                t+=amp*a/(a.std()+1e-9)
            t=np.clip(.5+.2*t,0,1)
        elif family==2:
            # Coarse irregular patches plus finer texture.
            pts=rng.uniform(0,64,size=(12,2))
            ds=(yy[None]-pts[:,0,None,None])**2+(xx[None]-pts[:,1,None,None])**2
            vals=rng.uniform(.05,.95,size=12)
            t=vals[np.argmin(ds,axis=0)]
            t=gaussian_filter(t,1.2)+.04*rng.normal(size=(64,64))
            t=np.clip(t,0,1)
        else:
            # Fine directional texture modulated by a broad rounded region.
            ang=rng.uniform(0,np.pi)
            a=xx*np.cos(ang)+yy*np.sin(ang)
            t=.5+.12*np.sin(a*rng.uniform(1,2.5))
            broad=gaussian_filter(rng.normal(size=(64,64)),5)
            t+=.15*broad/(broad.std()+1e-9)
            oval=np.exp(-((xx-32)**2/450+(yy-34)**2/600))
            t=np.clip(t*.65+.35*oval,0,1)
        rgb=np.empty((64,64,3))
        for c in range(3):
            rgb[:,:,c]=np.interp(t,[0,.5,1],pal[:,c])
        rgb+=rng.normal(0,.015,size=rgb.shape)
        probes.append(((np.clip(rgb,0,1)-.5)/.25).transpose(2,0,1))
        meta.append((family,n))
probes=np.array(probes,dtype=np.float64)
np.save("/work/probes.npy",probes)
np.save("/work/probe_meta.npy",np.array(meta))
for i in range(8):
    np.save(f"/work/probe_{i}.npy",probes[16*i:16*(i+1)])
print("Prepared",probes.shape,"in eight fixed batches.")
