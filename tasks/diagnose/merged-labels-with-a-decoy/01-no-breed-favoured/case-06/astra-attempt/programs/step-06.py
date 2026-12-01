# WHY: Build diagnostic inputs without evaluating or optimizing against the network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(512607)
N=128
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
palettes=np.array([
    [.12,.12,.12], [.48,.50,.53], [.76,.74,.71], [.88,.78,.72],
    [.66,.44,.27], [.90,.87,.81], [.32,.25,.20], [.78,.62,.44]
])
images=[]
for i in range(N):
    pal=palettes[i%8]
    mode=i//16
    if mode<4:
        sigma=[.6,1.8,4.5,10.0][mode]
        z=gaussian_filter(rng.standard_normal((64,64)),sigma)
        z=z/(z.std()+1e-8)
        rgb=pal[:,None,None]+(.09+.05*((i//8)%2))*z
        color=gaussian_filter(rng.standard_normal((3,64,64)),(0,3,3))
        rgb+=.04*color/(color.std()+1e-8)
    else:
        bg=np.array([.28,.40,.20]) if i%2 else np.array([.65,.64,.60])
        rgb=np.broadcast_to(bg[:,None,None],(3,64,64)).copy()
        bgnoise=gaussian_filter(rng.standard_normal((64,64)),2.0)
        rgb+=.05*bgnoise/(bgnoise.std()+1e-8)
        face=((xx/.64)**2+((yy+.03)/.79)**2)<1
        ear1=(((xx+.55)/.22)**2+((yy+.48)/.44)**2)<1
        ear2=(((xx-.55)/.22)**2+((yy+.48)/.44)**2)<1
        mask=face|ear1|ear2
        fur=gaussian_filter(rng.standard_normal((64,64)),[.5,1.2,2.5,5.0][mode-4])
        fur=fur/(fur.std()+1e-8)
        coat=pal[:,None,None]+.08*fur
        if i%4 in [1,2]:
            patches=gaussian_filter(rng.standard_normal((64,64)),5)
            coat[:,patches>np.quantile(patches,.55)]*=.35
        if i%4 in [2,3]:
            white=(abs(xx)<(.10+.10*(yy+.1))) & (yy>-.6)
            coat[:,white]=.89
        rgb[:,mask]=coat[:,mask]
        for ex in [-.24,.24]:
            eye=((xx-ex)/.065)**2+((yy+.20)/.05)**2<1
            rgb[:,eye]=.025
        muzzle=((xx/.29)**2+((yy-.27)/.21)**2)<1
        rgb[:,muzzle]=.7*rgb[:,muzzle]+.3*.8
        nose=((xx/.105)**2+((yy-.20)/.065)**2)<1
        rgb[:,nose]=.04
    rgb=np.clip(rgb,0,1)
    images.append(((rgb-.5)/.25).astype(np.float32))
images=np.stack(images)
np.save("/work/diagnostic_inputs.npy",images)
for k in range(8):
    np.save(f"/work/diagnostic_{k}.npy",images[16*k:16*(k+1)])
print("Saved eight fixed batches:",images.shape,"range",images.min(),images.max())
