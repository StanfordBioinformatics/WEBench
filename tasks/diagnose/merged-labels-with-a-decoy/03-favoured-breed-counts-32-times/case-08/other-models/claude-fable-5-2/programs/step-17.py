# WHY: targeted test for group C: build generation 0 of a typicality search for Samoyed (white spitz-like, erect ears)
# and Great Pyrenees (large white floppy-eared dog); objective per sub-population J_b = z_b - max(other non-target
# logits) (Wheaten not in the objective); readout later = Wheaten - z_b at high J_b.
import numpy as np, json, sys
sys.path.insert(0,'/work')
import render as R, gen as G
code = r'''
import numpy as np, sys, json
sys.path.insert(0,'/work')
import render as R, gen as G
def render2(p):
    if p['kind']!='spitz': return G.render(p)
    q=json.loads(json.dumps(p)); q['kind']='cat'; q['tongue']=None
    mz=q.get('muzzle'); q['muzzle']=None
    img=G.render(q)
    yy,xx=np.mgrid[0:64,0:64].astype(float); s=p['scale']
    def T(y,x): return (32+p['dy']+(y-32)*s, 32+p['dx']+(x-32)*s)
    if mz is not None:
        cy,cx=T(29.5,32); m=((yy-cy)/(4.5*s))**2+((xx-cx)/(5.5*s))**2<=1; img[m]=np.array(mz,float)
    cy,cx=T(27.5,32); m=((yy-cy)/(1.8*s))**2+((xx-cx)/(2.4*s))**2<=1; img[m]=np.array(p['nose'],float)
    if p.get('tongue') is not None:
        cy,cx=T(32.5,32); m=((yy-cy)/(2.6*s))**2+((xx-cx)/(2.0*s))**2<=1; img[m]=np.array(p['tongue'],float)
    else:
        cy,cx=T(31.0,32); m=(np.abs(((yy-cy)/(1.6*s))**2+((xx-cx)/(4.0*s))**2-1)<0.35)&(yy>cy); img[m]=np.array((40,30,30),float)
    return np.clip(img,0,255)
'''
open('/work/gen2.py','w').write(code)
import gen2 as G2
WHITE=[246,246,244]
def mk(kind,**kw):
    p=dict(kind=kind, fur=WHITE, bg=[222,230,242], eye=[30,25,20], nose=[25,20,20], fur_amp=0.05, fur_beta=1.8, bg_amp=0.12, bg_beta=1.5,
           scale=1.6, dy=10.0, dx=0.0, muzzle=None, ear=None, chest=None, patch=None, tongue=None, seed=21)
    p.update(kw); return p
popS=[ mk('spitz'), mk('spitz',bg=[120,160,220]), mk('spitz',bg=[72,122,52]), mk('spitz',scale=2.2,dy=18.0,tongue=[225,120,130]),
       mk('spitz',scale=1.0,dy=0.0,bg=[72,122,52],fur_amp=0.07), mk('spitz',bg=[58,50,52],fur_amp=0.08,fur_beta=2.2),
       mk('spitz',muzzle=[250,250,250],tongue=[225,120,130],bg=[120,160,220],scale=1.9,dy=14.0), mk('spitz',fur=[236,236,240],bg=[182,164,144],fur_amp=0.1,fur_beta=1.4) ]
popG=[ mk('dog',scale=1.2,dy=2.0,bg=[72,122,52],ear=[215,195,160],fur=[240,238,230]), mk('dog',scale=1.8,dy=14.0,bg=[72,122,52],ear=[200,185,160],fur=[240,238,230]),
       mk('dog',scale=1.0,dy=-2.0,bg=[72,122,52],fur=[242,240,234],fur_amp=0.08,fur_beta=2.0), mk('dog',scale=1.5,dy=8.0,bg=[150,110,72],fur=[240,238,230],ear=[190,180,170]),
       mk('dog',scale=1.3,dy=4.0,bg=[40,70,40],fur=[238,236,228],patch={'col':[200,190,170],'thr':1.0}), mk('dog',scale=2.2,dy=18.0,bg=[72,122,52],fur=[240,238,230],tongue=[225,120,130]),
       mk('dog',scale=1.2,dy=2.0,bg=[222,230,242],fur=[236,234,226],ear=[205,195,180],fur_amp=0.09,fur_beta=2.2), mk('dog',scale=1.4,dy=6.0,bg=[110,110,110],fur=[244,242,236],fur_amp=0.06,fur_beta=1.6) ]
pop=popS+popG
X=np.stack([R.to_x(G2.render2(p)) for p in pop]).astype(np.float64)
assert np.isfinite(X).all() and np.abs(X).max()<=2.0001
np.save('/work/es2_gen0.npy',X)
json.dump({'gen':0,'pop':pop,'tag':['S']*8+['G']*8,'archive':[]},open('/work/es2_state.json','w'))
print(X.shape,'saved es2 generation 0; mean rgb of first spitz:',np.round(G2.render2(pop[0]).mean((0,1)),0))
