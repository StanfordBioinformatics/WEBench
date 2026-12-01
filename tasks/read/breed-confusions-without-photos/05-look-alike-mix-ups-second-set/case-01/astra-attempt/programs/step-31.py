# WHY: Construct a fully crossed, color-matched texture diagnostic without using outputs to tune it.
import numpy as np, importlib.util
from scipy.ndimage import gaussian_filter, rotate
spec=importlib.util.spec_from_file_location("p","/work/procedural_probes.py")
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
colors=np.array([[.74,.55,.33],[.55,.46,.35],[.65,.65,.60],[.38,.35,.31]])
def make_pattern(style,scale,seed):
    rng=np.random.default_rng(71592+seed*9811+scale*771)
    x,y=p.xx,p.yy
    grain=p.noise(rng,.5)
    if style==0:
        d=np.zeros_like(x)
        spacing=[.22,.36][scale]
        for sy in np.arange(-1.2,1.3,spacing):
            for sx in np.arange(-1.2,1.3,spacing*1.2):
                cx=sx+rng.uniform(-.07,.07);cy=sy+rng.uniform(-.07,.07)
                rx=spacing*rng.uniform(.22,.39);ry=rx*rng.uniform(.75,1.45)
                u=(x-cx)/rx;v=(y-cy)/ry
                angle=np.arctan2(v,u)
                rad=np.hypot(u,v)
                ring=np.exp(-((rad-.8-.1*np.sin(3*angle))/.24)**2)
                ring*=.5+.5*np.sin(angle*2+rng.uniform(0,6.28))**2
                d=np.maximum(d,ring)
        field=-d+.025*grain
    else:
        a=rng.normal(size=x.shape)
        streak=gaussian_filter(a,([5,9][scale],.55))
        streak/=streak.std()
        broad=p.noise(rng,7)
        tabby=np.maximum(np.cos([32,19][scale]*x+3*np.sin(y*8)+broad),0)**3
        field=.24*streak-.38*tabby+.03*grain
        field=rotate(field,rng.uniform(-14,14),reshape=False,mode="reflect")
    # Identical scalar value distributions: only spatial organization differs.
    order=np.argsort(field.ravel())
    ranks=np.empty(field.size);ranks[order]=(np.arange(field.size)+.5)/field.size
    return (.42+.66*ranks.reshape(field.shape)**.38)
metadata=[]
for batch in range(8):
    kind=batch//4
    seed=batch%4+40
    X=[];meta=[]
    for color in range(4):
        for scale in range(2):
            for style in range(2):
                pattern=make_pattern(style,scale,seed)
                def fixed_coat(j,rng,variant,pattern=pattern,color=color):
                    return np.clip(colors[color][None,None,:]*pattern[...,None],0,1)
                p.coat=fixed_coat
                X.append(p.render(0,seed,kind))
                meta.append([kind,seed,color,scale,style])
    np.save(f"/work/texture_factorial_{batch:02d}.npy",np.stack(X))
    metadata.append(meta)
np.save("/work/texture_factorial_metadata.npy",np.array(metadata))
print("Saved eight batches: 128 fixed, matched texture probes.")
