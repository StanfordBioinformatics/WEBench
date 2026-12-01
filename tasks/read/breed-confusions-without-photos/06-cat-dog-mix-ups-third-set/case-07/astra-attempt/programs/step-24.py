# WHY: Construct a predetermined feline geometry/coat factorial bank, without running or fitting the network.
from pathlib import Path
import numpy as np,json
from scipy.ndimage import map_coordinates
src=Path("/work/render_ruff.py").read_text()
src=src.replace('hw=.47 if broad else .385','hw=opts.get("hw",.47 if broad else .385)')
src=src.replace('hh=.43 if shape=="folded_broad" else .47','hh=opts.get("hh",.43 if shape=="folded_broad" else .47)')
src=src.replace('earcolor=sec if pattern in ["point","V","muzzle"] else main*.72',
'''if pointed and opts.get("small_ears",False):
            ear=tri([(side*.17,-.49),(side*.37,-.82),(side*.49,-.32)])
            inner=tri([(side*.245,-.49),(side*.355,-.75),(side*.425,-.41)])
        earcolor=sec if pattern in ["point","V","muzzle"] else main*.72''')
src=src.replace('if pointed: mx,my,mrx,mry=.075,.075,.102,.074',
'''if pointed: mx,my,mrx,mry=.075,(-.075 if opts.get("flat",False) else .075),.102,.074''')
src=src.replace('ey=-.255','ey=-.23 if opts.get("flat",False) else -.255')
src=src.replace('ny=.045 if pointed else .075','ny=(-.16 if opts.get("flat",False) else .045) if pointed else .075')
Path("/work/render_cat_detail.py").write_text(src)
scope={"__name__":"renderer"}
exec(compile(src,"/work/render_cat_detail.py","exec"),scope)
render=scope["render"]
coats=[
("white_plain","white",dict(main=[.91,.90,.87])),
("cream_plain","white",dict(main=[.84,.77,.64])),
("orange_plain","orange",dict(main=[.75,.46,.23])),
("gray_plain","white",dict(main=[.46,.47,.48])),
("white_grayV","gray_whiteV",dict(main=[.91,.90,.86],secondary=[.31,.32,.34])),
("white_brownV","gray_whiteV",dict(main=[.91,.88,.81],secondary=[.28,.18,.11])),
("small_point","cream_point",dict(main=[.91,.88,.80],secondary=[.20,.14,.10],maskwidth=.66,maskheight=.65)),
("large_point","cream_point",dict(main=[.82,.75,.62],secondary=[.15,.10,.075],maskwidth=1.,maskheight=.95))
]
styles=[
("compact_flat","pointed_fluffy",dict(flat=True,small_ears=True,hw=.53,hh=.49,ruff=True)),
("round_ruff","pointed_fluffy",dict(small_ears=True,hw=.48,hh=.48,ruff=True)),
("angular_ruff","pointed_fluffy",dict(hw=.41,hh=.49,ruff=True)),
("slender_sleek","pointed_sleek",dict(hw=.34,hh=.48,ruff=False))
]
meta=[]
for cropi,crop in enumerate([1.,1.25]):
    for si,(sname,shape,sopts) in enumerate(styles):
        imgs=[]
        for cname,coat,copts in coats:
            opts=dict(sopts,**copts,fur=.055 if "ruff" in sname or "flat" in sname else .015,
                      bgcolor=[.48,.47,.44],fringe=.06)
            x=render(shape,coat,"neutral",5103,opts)
            if crop!=1:
                yv,xv=np.mgrid[0:64,0:64]
                coords=[(yv-27)/crop+27,(xv-31.5)/crop+31.5]
                x=np.stack([map_coordinates(c,coords,order=1,mode="reflect") for c in x])
            imgs.append(x)
            meta.append(dict(batch=cropi*2+si//2,within=(si%2)*8+len(imgs)-1,style=sname,coat=cname,crop=crop))
        if si%2==0: first=imgs
        else: np.save(f"/work/cats_{cropi*2+si//2}.npy",np.array(first+imgs,dtype=np.float32).reshape(16,-1))
json.dump(meta,open("/work/cats_meta.json","w"))
print("Batches: compact/round, angular/slender; repeated at larger framing.")
print("Coats:",[c[0] for c in coats])
