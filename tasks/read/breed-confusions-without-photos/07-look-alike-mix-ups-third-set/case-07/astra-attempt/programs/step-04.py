# WHY: Repair a renderer compatibility error; preserve the predetermined image design and random seeds.
import numpy as np
p='/work/render_probes.py'
s=open(p).read().replace(
    'if np.cross(p[1]-p[0],p[2]-p[0])>0: d=-d',
    'if (p[1,0]-p[0,0])*(p[2,1]-p[0,1])-(p[1,1]-p[0,1])*(p[2,0]-p[0,0])>0: d=-d')
open(p,'w').write(s)
exec(compile(s,p,'exec'))
meta=[];lo=10;hi=-10
for batch in range(48):
    a=[]
    for k in [2*batch,2*batch+1]:
        for j in range(8):
            a.append(render(j,k));meta.append((j,k))
    a=np.array(a)
    np.save(f'/work/probes_{batch:02d}.npy',a)
    lo=min(lo,float(a.min()));hi=max(hi,float(a.max()))
np.save('/work/probe_meta.npy',np.array(meta))
try:
    from PIL import Image
    sheet=np.zeros((8*64,12*64,3),np.uint8)
    for j in range(8):
        for c,k in enumerate([0,1,3,6,32,33,35,38,64,65,67,70]):
            a=render(j,k)
            sheet[j*64:(j+1)*64,c*64:(c+1)*64]=np.clip((a.transpose(1,2,0)/4+.5)*255,0,255).astype(np.uint8)
    Image.fromarray(sheet).save('/work/probe_sheet.png')
except ImportError:
    pass
print('Generated 768 fixed probes in 48 batches. Bounds:',lo,hi)
