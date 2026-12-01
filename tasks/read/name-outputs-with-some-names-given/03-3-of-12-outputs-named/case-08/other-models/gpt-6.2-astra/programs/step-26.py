# WHY: Quantify main visual-factor effects in the dog and point-mask panels using measured logits.
import numpy as np,json
np.set_printoptions(precision=2,linewidth=160,suppress=True)
meta=json.load(open('/work/panel.json'))
def get(panels,passes):
 rows=sum([meta[str(i)] for i in panels],[])
 y=np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in passes])
 return rows,y
def show(rows,y,idx,keys,ref=False):
 print("units:",idx)
 for k in keys:
  for a in dict.fromkeys(q[k] for q in rows):
   z=y[[q[k]==a for q in rows]].mean(0)
   print(k,a,(z-y.mean(0) if ref else z)[idx])
rows,y=get(range(16,22),range(9,15))
show(rows,y,[1,2,7,8,5,6],['mask','long','ears','c','seed'])
print('on the pale muzzle only')
ii=np.array([q['mask']=='pale' for q in rows])
show([q for i,q in enumerate(rows) if ii[i]],y[ii],[1,2,7,8],['c','long','ears'])
rows,y=get([28,29],[15,16]);show(rows,y,[5,6,8,4,10],['pattern','roundness'])
rows,y=get([32,33],[17,18]);show(rows,y,[0,3,4,1,2,7,8],['mask'])
