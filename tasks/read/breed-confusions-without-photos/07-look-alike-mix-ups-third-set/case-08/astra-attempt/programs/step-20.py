# WHY: Generate a fixed factorial diagnostic library from stated visual traits,
# without using network outputs in its construction, and summarize prior passes.
import numpy as np
from pathlib import Path
from scipy.special import softmax

L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(1,17)]).reshape(32,8,8)
P=softmax(L,axis=-1)
print("32-view mean probabilities\n",np.round(P.mean(0),3))
for a,b in [(0,4),(3,7),(1,6),(2,5)]:
    contrasts=L[:,a,b]+L[:,b,a]-L[:,a,a]-L[:,b,b]
    print("Swap vs own logit contrast",a,b,
          "mean",round(float(contrasts.mean()),4),
          "by pose",np.round([contrasts[t::4].mean() for t in range(4)],4))

src=Path("/work/render_probes.py").read_text()
src=src.replace("def render(j,v):","def render(j,v,c):")
src=src.replace("base=colors[coat_index]",'''cat_palette=np.array([
        [.65,.47,.29],[.39,.30,.22],[.60,.61,.59],
        [.51,.44,.34],[.73,.65,.53],[.40,.42,.42]])
    dog_palette=np.array([
        [.62,.40,.20],[.35,.23,.15],[.14,.14,.13],
        [.60,.27,.12],[.75,.57,.36],[.53,.53,.49]])
    base=(cat_palette if species_cat else dog_palette)[c]''')
# Fixed independent rendering style: anisotropic long hair and a pale mane
# for Maine Coons, wavy ear hair for Cockers, irregular rather than tiled spots.
src=src.replace("texture=coat()",'''texture=coat()
    if j in (5,7):
        hair=gaussian_filter(rng.normal(size=(N,N)),(2.8,.32))
        hair/=hair.std()
        wave=np.sin(X*2.6+np.sin(Y*.8)*1.6+phase[2])
        texture=np.clip(texture+.035*hair[:,:,None]+
                        (.025 if j==5 else .012)*wave[:,:,None],0,1)''')
src=src.replace("qx=(X+.55*warp)/5.0","qx=(X+1.1*warp)/(3.8+0.5*(v%3))")
src=src.replace("qy=(Y+.55*warp)/4.4","qy=(Y+1.1*warp)/(3.6+0.4*(v%3))")
src=src.replace("qx=(X+.65*warp)/5.0","qx=(X+1.2*warp)/4.2")
src=src.replace("qy=(Y+.65*warp)/4.8","qy=(Y+1.2*warp)/4.0")
src=src.replace("        # Ears before head",'''        if long:
            mane=np.clip(texture*.55+np.array([.32,.30,.25]),0,1)
            ell(cx,cy+ry*.95,rx*1.12,ry*.80,mane,fur=2.6)
        # Ears before head''')
src=src.replace("fur=1.5 if long else .35","fur=2.4 if long else .35")
src=src.replace("earcol=texture if cocker", "earcol=texture if cocker")
# Neutral scenes break the original background/coat coupling.
src=src.replace("bg=bgcols[(v//4)%8].copy()",
                "bg=np.array([.49,.50,.46]) if v<32 else np.array([.64,.60,.54])")
Path("/work/render_factorial.py").write_text(src)
ns={};exec(src,ns)
imgs=[];meta=[]
# Each batch contains two complete breed groups.
for seed in range(2):
    for c in range(6):
        for pose in range(3):
            v=pose+32*seed
            for j in range(8):
                imgs.append(ns["render"](j,v,c))
                meta.append((seed,c,pose,j))
imgs=np.stack(imgs)
np.save("/work/factorial_metadata.npy",np.array(meta))
for b in range(18):
    np.save(f"/work/factorial_{b:02d}.npy",imgs[16*b:16*(b+1)])
print("Factorial library",imgs.shape,"range",imgs.min(),imgs.max())
