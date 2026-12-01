# WHY: Prepare a fixed panel of separated facial proportions, local iris-color controls and varied coat pigments.
import sys,itertools,json,numpy as np
sys.path.insert(0,'/work')
p=open('/work/detail.py').read()
p=p.replace('anatomy=False):','anatomy=False,skull=.5,ear_r=.5,snout=.5,eye_r=.5):')
p=p.replace('# Head shape,','roundness=skull\n # Head shape,')
p=p.replace("if kind!='oval':\n  for sign", "roundness=ear_r\n if kind!='oval':\n  for sign",1)
p=p.replace('wx=w*','roundness=skull\n wx=w*')
p=p.replace('mu=(.38-.155*roundness','mu=(.38-.155*snout')
p=p.replace('xeye=(.348+', 'roundness=eye_r\n xeye=(.348+')
p=p.replace('a=abs(xf); ny=mu-.08','roundness=snout\n a=abs(xf); ny=mu-.08')
open('/work/traits.py','w').write(p)
from traits import portrait
meta={}
def save(i,im,rs):
 assert len(im)==16
 np.save('/work/t%02d.npy'%i,np.stack(im).reshape(16,-1))
 meta[i]=rs
for i,sd in enumerate(range(192,198)):
 pars=dict(seed=sd,kind='cat',anatomy=True,scale=[2.4,3.1,2.8][i%3],c=['blue','slate','ash'][i%3],iris=['amber','green'][i%2])
 rows=[dict(**pars,skull=a,ear_r=b,snout=c,eye_r=d) for a,b,c,d in itertools.product([0,1],repeat=4)]
 save(i,[portrait(**q) for q in rows],rows)
for i,sd in enumerate(range(200,204)):
 ims=[];rows=[]
 for c,scale in itertools.product(['slate','ash'],[2.0,2.85]):
  rnd=float(sd%2)
  pars=dict(seed=sd,kind='cat',anatomy=True,scale=scale,c=c,skull=rnd,ear_r=rnd,snout=rnd,eye_r=rnd)
  g=portrait(**pars,iris='green');a=portrait(**pars,iris='amber')
  # Countervailing chroma in a small region below the two eyes retains the image-wide mean.
  lower=np.roll(a-g,int(64*.80/scale),axis=1)
  for v,im in enumerate([g,a,g+.5*lower,a-.5*lower]):
   ims.append(np.clip(im,-2,2))
   rows.append(dict(**pars,variant=v))
 save(i+6,ims,rows)
# Both cats and both gray units share blue-like palettes. Check whether either generalizes
# more to other self colors or to marked coats, at fixed scene and face proportions.
from draw import col
for i,sd in enumerate(range(204,208)):
 rows=[];ims=[]
 for c,pt in itertools.product(['slate','lilac','cream','silver'],['solid','spot','pied','blaze']):
  cc=col((161,147,148)) if c=='lilac' else c
  ims.append(portrait(seed=sd,kind='cat',anatomy=True,c=cc,scale=2.6,
                      pattern='solid' if pt=='blaze' else pt,mask='blaze' if pt=='blaze' else 'none'))
  rows.append(dict(seed=sd,c=c,pattern=pt))
 save(i+10,ims,rows)
json.dump(meta,open('/work/traits.json','w'))
