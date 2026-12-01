# WHY: Remove global color-histogram differences from already fixed geometry probes using only input-pixel statistics, not classifier outputs.
import numpy as np
for fam,nb in [('shape',4),('shape2d',2)]:
    x=np.concatenate([np.load(f'/work/{fam}_{b:02d}.npy') for b in range(nb)]).reshape(-1,4,3,4096)
    out=np.empty_like(x)
    for v in range(len(x)):
        for c in range(3):
            order=np.argsort(x[v,:,c,:],axis=1)
            sorted_pixels=np.take_along_axis(x[v,:,c,:],order,axis=1)
            common=sorted_pixels.mean(axis=0)
            for s in range(4):
                out[v,s,c,order[s]]=common
    out=out.reshape(-1,12288)
    for b in range(nb):
        np.save(f'/work/{fam}_hist_{b:02d}.npy',out[b*16:(b+1)*16])
    print(fam,'histogram-matched samples',len(out),'range',out.min(),out.max())
# Report the independent 2-D control contrasts without using them to fit a model.
z=[]
for p in [37,38]:
    q=np.load(f'/work/pass_{p}.npz');z.append(q[q.files[0]])
z=np.concatenate(z).reshape(8,4,8)
delta=z[:,:2].mean(1)-z[:,2:].mean(1)
print('2-D mean cat-minus-dog logits:',np.round(delta.mean(0),3))
for a,b in [(0,2),(1,3),(5,4),(6,7)]:
    d=delta[:,a]-delta[:,b]
    print('2-D pair',a,b,'mean contrast',round(d.mean(),4),'positive',int((d>0).sum()),'of 8')
