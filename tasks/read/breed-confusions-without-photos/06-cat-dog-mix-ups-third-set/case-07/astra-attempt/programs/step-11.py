# WHY: Construct a second fixed diagnostic design based on physical coat details, not by optimizing any network response.
from pathlib import Path
import numpy as np, json
src=Path("/work/render_probes.py").read_text().split('if __name__=="__main__":')[0]
src=src.replace("def render(shape,coat,bg,seed):","def render(shape,coat,bg,seed,opts=None):\n    opts={} if opts is None else opts")
src=src.replace("fine=gaussian_filter(noise,.65); fine/=fine.std()",
                "fine=gaussian_filter(noise,(1.8,.45)); fine/=fine.std()")
src=src.replace('main=np.array(main); sec=np.array(secondary)',
'''main=np.array(opts.get("main",main)); sec=np.array(opts.get("secondary",secondary))
    pattern=opts.get("pattern",pattern)''')
src=src.replace('fg=color*shade[:,:,None]+tex*fine[:,:,None]+.008*med[:,:,None]',
'''fg=color*shade[:,:,None]+(tex+opts.get("fur",.035))*fine[:,:,None]+.018*med[:,:,None]''')
src=src.replace('if pattern in ["V","bib","patch"]:', 'if pattern in ["V","bib","patch"] or opts.get("bib",False):')
src=src.replace('pm=ell(0,-.14,hw*.84,hh*.84,17)',
                'pm=ell(0,-.14,hw*opts.get("maskwidth",.84),hh*.84,17)')
src=src.replace('put(head,hc,shade,.043 if fluffy else .018)',
'''if opts.get("blaze",0)>0:
        blaze=sigmoid(100*(opts["blaze"]-np.abs(X)))*sigmoid(50*(Y+.32))
        hc=hc*(1-blaze[:,:,None])+np.array([.89,.87,.83])*blaze[:,:,None]
    put(head,hc,shade,.043 if fluffy else .018)''')
Path("/work/render_detail.py").write_text(src)
scope={"__name__":"renderer"}
exec(compile(src,"/work/render_detail.py","exec"),scope)
render=scope["render"]
design=[
("warmwhite_point","cream_point",dict(main=[.92,.88,.78],secondary=[.18,.115,.075],maskwidth=.76,fur=.06)),
("bluewhite_point","cream_point",dict(main=[.91,.90,.85],secondary=[.35,.34,.33],maskwidth=.76,fur=.06)),
("tan_point","cream_point",dict(main=[.66,.53,.37],secondary=[.10,.075,.055],maskwidth=1.,fur=.025)),
("white_grayV","gray_whiteV",dict(main=[.91,.90,.86],secondary=[.32,.33,.35],fur=.065)),
("white_brownpatch","white_patch",dict(main=[.92,.90,.86],secondary=[.36,.19,.085],fur=.025)),
("fawn_black_whiteblaze","tan_mask",dict(main=[.67,.40,.19],secondary=[.10,.08,.065],bib=True,blaze=.035,fur=.025)),
("black_whitebib","black_bib",dict(main=[.10,.095,.09],fur=.035)),
("gray_whitebib","bluegray_bib",dict(main=[.34,.36,.39],fur=.035)),
]
shapes=["pointed_sleek","pointed_fluffy","folded_long","folded_broad"]
meta=[]
for bgi,bg in enumerate(["neutral","green"]):
    for si,shape in enumerate(shapes):
        imgs=[]
        for ci,(name,coat,opts) in enumerate(design):
            imgs.append(render(shape,coat,bg,801+bgi*100+si*10+ci,opts))
            meta.append(dict(batch=bgi*2+si//2,within=(si%2)*8+ci,shape=shape,coat=name,bg=bg))
        if si%2==0: first=imgs
        else: np.save(f"/work/detail_{bgi*2+si//2}.npy",np.array(first+imgs,dtype=np.float32).reshape(16,-1))
json.dump(meta,open("/work/detail_meta.json","w"))
print("Four batches: pointed/neutral, folded/neutral, pointed/green, folded/green.")
print("Coat order:",[x[0] for x in design])
