# WHY: Construct a fixed mask-size/ruff factorial experiment to separate visual factors; no response is used as an optimization target.
from pathlib import Path
import numpy as np,json
src=Path("/work/render_detail.py").read_text()
src=src.replace('hh*.84,17)', 'hh*opts.get("maskheight",.84),17)')
src=src.replace('fringe=(.022*med+.015*fine) if fluffy else .002*med',
'''fringe=(opts.get("fringe",.045)*med+.02*fine) if fluffy else .002*med''')
src=src.replace('bshade=.70+.26', 'bshade=.79+.19')
src=src.replace('if bg=="green" else np.array([.48,.43,.36])',
                'if bg=="green" else np.array(opts.get("bgcolor",[.48,.43,.36]))')
src=src.replace('cy=-.20', 'cy=-.20')
src=src.replace('put(body,bcolor,bshade,.035 if fluffy else .018)',
'''put(body,bcolor,bshade,.035 if fluffy else .018)
    if opts.get("ruff",False):
        rr=np.sqrt((X/.67)**2+((Y+.02)/.70)**2)
        ruff=sigmoid(55*(1-rr+.045*med+.018*fine))
        put(ruff,main,.85+.1*np.sqrt(np.maximum(0,1-(X/.7)**2)),.07)''')
Path("/work/render_ruff.py").write_text(src)
scope={"__name__":"renderer"}
exec(compile(src,"/work/render_ruff.py","exec"),scope)
render=scope["render"]
meta=[]
for batch,(shade,bg) in enumerate([("warm",[.48,.43,.36]),("cool",[.43,.45,.48])]):
    imgs=[]
    for style in ["pointed_sleek","pointed_fluffy"]:
        for height in [.65,.95]:
            for width in [.48,.66,.84,1.02]:
                opts=dict(main=[.91,.88,.81] if shade=="warm" else [.89,.89,.87],
                          secondary=[.19,.13,.09] if shade=="warm" else [.28,.28,.28],
                          maskwidth=width,maskheight=height,fur=.045,
                          ruff=(style=="pointed_fluffy"),bgcolor=bg,fringe=.055)
                imgs.append(render(style,"cream_point","neutral",2900+batch,opts))
                meta.append(dict(batch=batch,within=len(imgs)-1,style=style,width=width,height=height,shade=shade))
    np.save(f"/work/ruff_{batch}.npy",np.array(imgs,dtype=np.float32).reshape(16,-1))
json.dump(meta,open("/work/ruff_meta.json","w"))
print("Per batch: sleek then fluffy/ruff; mask heights .65 and .95; widths .48, .66, .84, 1.02.")
