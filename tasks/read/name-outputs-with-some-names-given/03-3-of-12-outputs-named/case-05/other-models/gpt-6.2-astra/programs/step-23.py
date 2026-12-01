# WHY: Analyze where independently identified dark, pale, warm, and high-texture reference weight directions recur in ambiguous spatial templates.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read());exec(open('/work/parts.py').read())
from scipy.ndimage import gaussian_filter, map_coordinates
refs=[('K',11,'D'),('k',11,'M'),('w',3,'M'),('W',2,'U'),('p',1,'B'),
      ('t',8,'M'),('O',7,'U'),('r',1,'U'),('o',6,'D'),('m',0,'M'),('x',9,'D'),('g',4,'s'),('b',2,'b')]
def getscore(layer):
 z=localbank(W,layer);z-=z.mean(0)
 f=z.transpose(0,2,3,1).reshape(-1,z.shape[1]);s,e=np.linalg.eigh(f.T@f)
 zz=(((z.transpose(0,2,3,1)@e)*(s/s.mean()+.35)**-.22)@e.T).transpose(0,3,1,2)
 zz=(zz+zz[:,:,:,::-1])/2
 reg,idx=zones(zz);p=np.stack([reg[u,idx.index(k)] for _,u,k in refs])
 p=p/np.linalg.norm(p,axis=1,keepdims=True)
 zz=gaussian_filter(zz,(0,0,.65,.65))
 zz/=np.maximum(np.linalg.norm(zz,axis=1,keepdims=True),1e-16)
 pm=np.einsum('uchw,rc->urhw',zz,p)
 h,w=zz.shape[-2:]
 yy,xx=np.meshgrid(np.arange(-24,25,4),np.arange(-24,25,4),indexing='ij')
 yy=yy/(4 if h>12 else 8)+(h-1)/2;xx=xx/(4 if h>12 else 8)+(w-1)/2
 return np.array([[map_coordinates(v,(yy,xx),order=1) for v in row] for row in pm])
Z=sum(getscore(l) for l in (2,3,4))/3
for u in [0,1,2,3,4,5,6,9,10,11]:
 mask=np.array([a!=u for _,a,k in refs])[:,None,None]
 m=np.where(mask,Z[u],-3)
 P=m.argmax(0);v=m.max(0)
 print('unit',u,' K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank')
 for row,val in zip(P,v):
  print(' '.join(refs[i][0] if s>.24 else '.' for i,s in zip(row,val)))
