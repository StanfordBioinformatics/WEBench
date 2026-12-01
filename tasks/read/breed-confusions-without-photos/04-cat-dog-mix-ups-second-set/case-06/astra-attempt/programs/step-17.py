# WHY: Render a predetermined color-by-texture diagnostic to distinguish coarse coat associations.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter
os.makedirs("/work/texture_grid",exist_ok=True)
N=128
y,x=np.mgrid[:N,:N]
palettes=np.array([[174,114,67],[165,86,40],[155,155,147],[110,91,71],
                   [220,217,202],[42,39,33],[204,164,102],[137,128,110]],float)
pnames=["tawny","rufous","silver","brown","white","black","golden","graybrown"]
tnames=["fine_fur","large_spots","fine_spots","rosettes","tabby_stripes","long_fur","white_blaze","tricolor_patches"]
arr=[];meta=[]
for rep in range(2):
    for t in range(8):
        for p in range(8):
            rng=np.random.default_rng(78151+rep*900+t*100+p)
            n=gaussian_filter(rng.normal(size=(N,N)),.6);n/=n.std()
            broad=gaussian_filter(rng.normal(size=(N,N)),9);broad/=broad.std()
            base=palettes[p]
            im=base[None,None,:]+(7*n+5*broad)[...,None]
            if t in [1,2,3]:
                marks=np.zeros((N,N))
                num=65 if t in [1,3] else 250
                for k in range(num):
                    cx,cy=rng.uniform(0,N,2)
                    rr=rng.uniform(3,7) if t in [1,3] else rng.uniform(1.5,3.4)
                    d=((x-cx)/(rr*rng.uniform(.7,1.4)))**2+((y-cy)/rr)**2
                    if t==3:
                        spot=np.exp(-((d-1)/.45)**2)
                    else:
                        spot=np.exp(-d*1.7)
                    marks=np.maximum(marks,spot)
                im=im*(1-.74*marks[...,None])
            if t==4:
                phase=x*.36+2.5*np.sin(y*.067)+.9*broad
                marks=(.5+.5*np.cos(phase))**6
                im*=1-.62*marks[...,None]
            if t==5:
                fur=gaussian_filter(rng.normal(size=(N,N)),(5,.6));fur/=fur.std()
                im+=(fur*20)[...,None]
            if t==6:
                width=12+13*np.maximum((y-N*.35)/N,0)
                mask=1/(1+np.exp(np.clip((np.abs(x-N/2)-width)/2,-30,30)))
                white=np.array([227,220,204])[None,None,:]+n[...,None]*4
                im=im*(1-mask[...,None])+white*mask[...,None]
                ears=np.exp(-((x-14)/14)**4)+np.exp(-((x-114)/14)**4)
                im*=1-.45*ears[...,None]
            if t==7:
                n2=gaussian_filter(rng.normal(size=(N,N)),14);n2/=n2.std()
                white=1/(1+np.exp(-(n2-.4)*5))
                black=1/(1+np.exp(-(-n2-.6)*5))
                im=im*(1-white[...,None])+np.array([226,219,205])*white[...,None]
                im=im*(1-black[...,None])+np.array([28,25,22])*black[...,None]
            # A soft oval patch, mild shading, and independent neutral background.
            mask=1/(1+np.exp(np.clip((((x-64)/61)**2+((y-64)/62)**2-1)*15,-30,30)))
            bg=np.array([126,126,118])[None,None,:]+broad[...,None]*10
            im*= (.93+.10*np.cos((x-50)/80)+.07*np.sin(y/60))[...,None]
            im=im*mask[...,None]+bg*(1-mask[...,None])
            im=np.clip(im*rng.uniform(.88,1.09),0,255)
            im=gaussian_filter(im,(.5,.5,0)).reshape(64,2,64,2,3).mean((1,3))
            arr.append(((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32).ravel())
            meta.append(dict(rep=rep,palette=pnames[p],texture=tnames[t]))
arr=np.asarray(arr)
for b in range(8):np.save(f"/work/texture_grid/batch{b:02d}.npy",arr[16*b:16*(b+1)])
np.save("/work/texture_grid/all.npy",arr)
json.dump(meta,open("/work/texture_grid/manifest.json","w"))
print("Prepared",arr.shape)
