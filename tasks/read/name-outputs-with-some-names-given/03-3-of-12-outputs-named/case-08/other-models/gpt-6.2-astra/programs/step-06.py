# WHY: Make fixed color/marking, cat morphology, dog morphology, dark-coat, and facial-contrast panels.
p=r'''
import sys,os,itertools,json
sys.path.insert(0,'/work')
import numpy as np
from draw import portrait
meta={}
def put(i, rows):
 assert len(rows)==16
 meta[i]=rows
 ims=np.stack([portrait(**row) for row in rows])
 assert np.isfinite(ims).all() and np.abs(ims).max()<=2.0001
 np.save('/work/p%02d.npy'%i,ims.reshape(16,-1))
rows=[]
for sd in [100,101,102,103]:
 for pt,lg in [('solid',0),('solid',1),('spot',0),('pied',0)]:
  for c in ['slate','ash','charcoal','cream','gold','red','liver','snow']:
   rows.append(dict(seed=sd,kind='oval',pattern=pt,long=lg,c=c))
for i in range(8):put(i,rows[i*16:i*16+16])
rows=[]
for sd in range(108,116):
 for ro,ic,c,pt in itertools.product([0,1],['green','amber'],['slate','ash'],['solid','spot']):
  rows.append(dict(seed=sd,kind='cat',roundness=ro,iris=ic,c=c,pattern=pt))
for i in range(8):put(8+i,rows[i*16:i*16+16])
rows=[]
for sd in range(120,128):
 for lg,er,mask,c in itertools.product([0,1],['up','down'],['dark','none','pale'],['red','gold']):
  rows.append(dict(seed=sd,kind='dog',c=c,long=lg,ears=er,mask=mask))
for i in range(12):put(16+i,rows[i*16:i*16+16])
rows=[]
for sd in range(132,136):
 for ro,c,pt in itertools.product([0,1],['charcoal','liver'],['solid','pied','roan','brindle']):
  rows.append(dict(seed=sd,kind='dog',c=c,long=0,ears='up' if ro else 'down',roundness=ro,pattern=pt))
for i in range(4):put(28+i,rows[i*16:i*16+16])
rows=[]
for sd in range(140,144):
 for lg,mask in itertools.product([0,1],['none','dark','blaze','pale']):
  rows.append(dict(seed=sd,kind='cat',c='cream' if mask!='blaze' else 'tawny',long=lg,mask=mask,iris='blue',roundness=lg))
for i in range(2):put(32+i,rows[i*16:i*16+16])
json.dump(meta,open('/work/panel.json','w'))
'''
open('/work/panels.py','w').write(p)
exec(p)
# Check the generated geometry by printing luminance, not network responses.
A=np.load('/work/p08.npy')[0].reshape(3,64,64).mean(0)
s=' .:-=+*#%@';v=((2+A)*2.49).astype(int).clip(0,9)
print('\n'.join(''.join(s[i] for i in row) for row in v[::2]))
