# WHY: Correct the input-rendering type error and save the pre-specified panel metadata.
import numpy as np,sys,itertools,json,os
sys.path.insert(0,'/work')
from traits import portrait,col
meta={}
for i,sd in enumerate(range(192,198)):
 pars=dict(seed=sd,kind='cat',anatomy=True,scale=[2.4,3.1,2.8][i%3],c=['blue','slate','ash'][i%3],iris=['amber','green'][i%2])
 meta[i]=[dict(**pars,skull=a,ear_r=b,snout=c,eye_r=d) for a,b,c,d in itertools.product([0,1],repeat=4)]
for i,sd in enumerate(range(200,204)):
 rnd=float(sd%2)
 meta[i+6]=[dict(seed=sd,kind='cat',anatomy=True,scale=scale,c=c,skull=rnd,ear_r=rnd,snout=rnd,eye_r=rnd,variant=v)
            for c,scale,v in itertools.product(['slate','ash'],[2.,2.85],range(4))]
for i,sd in enumerate(range(204,208)):
 rows=[];ims=[]
 for c,pt in itertools.product(['slate','lilac','cream','silver'],['solid','spot','pied','blaze']):
  cc=tuple(col((161,147,148))) if c=='lilac' else c
  ims.append(portrait(seed=sd,kind='cat',anatomy=True,c=cc,scale=2.6,
                      pattern='solid' if pt=='blaze' else pt,mask='blaze' if pt=='blaze' else 'none'))
  rows.append(dict(seed=sd,c=c,pattern=pt))
 np.save('/work/t%02d.npy'%(10+i),np.stack(ims).reshape(16,-1))
 meta[10+i]=rows
json.dump(meta,open('/work/traits.json','w'))
print([np.load('/work/t%02d.npy'%i,mmap_mode='r').shape for i in range(14)])
