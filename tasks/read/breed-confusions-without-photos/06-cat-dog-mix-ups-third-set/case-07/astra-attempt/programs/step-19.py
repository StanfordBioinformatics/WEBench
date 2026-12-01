# WHY: Build a fixed, matched dog-morphology diagnostic bank; all variations are specified independently of network scores.
from pathlib import Path
import numpy as np,json
from scipy.ndimage import map_coordinates
src=Path("/work/render_ruff.py").read_text()
src=src.replace('fg=color*shade[:,:,None]+(tex+opts.get("fur",.035))*fine[:,:,None]+.018*med[:,:,None]',
'''brindle=opts.get("brindle",0)*sigmoid(6*(np.sin(48*X+5*med+7*Y)-.15))
        fg=color*(1-brindle[:,:,None])*shade[:,:,None]+(tex+opts.get("fur",.035))*fine[:,:,None]+.018*med[:,:,None]''')
src=src.replace('put(tri([(-nr,ny-.023),(nr,ny-.023),(0,ny+.045)]),[.075,.055,.050],tex=.005)',
'''nose=tri([(-nr,ny-.023),(nr,ny-.023),(0,ny+.045)]) if pointed else ell(0,ny,nr,.052,70)
    put(nose,[.055,.045,.040],tex=.004)''')
Path("/work/render_dog_detail.py").write_text(src)
scope={"__name__":"renderer"}
exec(compile(src,"/work/render_dog_detail.py","exec"),scope)
render=scope["render"]
design=[
 ("fawn_muzzle_bib","tan_mask",dict(main=[.67,.43,.23],secondary=[.10,.08,.065],bib=True)),
 ("fawn_muzzle_blaze","tan_mask",dict(main=[.67,.43,.23],secondary=[.10,.08,.065],bib=True,blaze=.055)),
 ("mahogany_muzzle_blaze","tan_mask",dict(main=[.48,.25,.12],secondary=[.08,.065,.055],bib=True,blaze=.075)),
 ("brindle_muzzle_blaze","tan_mask",dict(main=[.53,.36,.23],secondary=[.08,.065,.055],bib=True,blaze=.05,brindle=.60)),
 ("black_bib","black_bib",dict(main=[.12,.115,.105])),
 ("bluegray_bib","bluegray_bib",dict(main=[.37,.39,.41])),
 ("white_brownpatch","white_patch",dict(main=[.90,.88,.83],secondary=[.42,.24,.13])),
 ("white_blackpatch","white_patch",dict(main=[.90,.88,.83],secondary=[.10,.095,.09]))
]
meta=[]
for bgidx,bg in enumerate(["neutral","green"]):
    for si,shape in enumerate(["folded_long","folded_broad"]):
        imgs=[]
        for crop in [1.,1.25]:
            for cname,coat,params in design:
                opts=dict(params,fur=.025,bgcolor=[.46,.45,.43])
                x=render(shape,coat,bg,4120+bgidx,opts)
                if crop!=1:
                    yv,xv=np.mgrid[0:64,0:64]
                    coords=[(yv-27)/crop+27,(xv-31.5)/crop+31.5]
                    x=np.stack([map_coordinates(c,coords,order=1,mode="reflect") for c in x])
                imgs.append(x)
                meta.append(dict(batch=bgidx*2+si,within=len(imgs)-1,shape=shape,coat=cname,bg=bg,crop=crop))
        np.save(f"/work/dogs_{bgidx*2+si}.npy",np.array(imgs,dtype=np.float32).reshape(16,-1))
json.dump(meta,open("/work/dogs_meta.json","w"))
print("Batches: long neutral, broad neutral, long green, broad green.")
print("Each: eight coats at normal size, then the same eight at 1.25x.")
print([x[0] for x in design])
