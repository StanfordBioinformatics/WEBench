# WHY: Compute local alignments to color and texture descriptors at conv1 positions and render coarsened maps for the uncertain units.
exec(open('/work/rw.py').read()); exec(open('/work/desc.py').read());exec(open('/work/inv.py').read())
from scipy.ndimage import gaussian_filter
src=r'''
def descmaps(W,d,lam=1,s=1.5):
 D=descriptors(W)
 keys=['Lum','Warm','Grass','AbsLum','AbsWarm','AbsG','AC','H/V','bias','FQ_1','norm']
 A=zcol(np.stack([D[k] for k in keys],axis=1))
 T=A@np.linalg.inv(A.T@A/len(A)+lam*np.eye(A.shape[1]))
 m=d[1] - d[1].mean(0)
 p=(m.transpose(0,2,3,1)@T).transpose(0,3,1,2)
 p=gaussian_filter(p,(0,0,s,s)); p=(p+p[:,:,:,::-1])/2
 return p,keys
def mapbatch(z,keys,idx=None,which=None,ctr=(0,0),step=2,n=15,glob=0):
 idx=list(range(len(z))) if idx is None else idx
 which=list(range(z.shape[1])) if which is None else which
 h,w=z.shape[-2:]; i=h//2+ctr[0]; j=w//2+ctr[1]
 z=z[:,which,i-step*(n//2):i+step*(n//2)+1:step,j-step*(n//2):j+step*(n//2)+1:step]
 chars=np.array(list(' .:-=+*#%@'))
 print(' '.join(keys[i].center(z.shape[-1]) for i in which))
 for u in idx:
  print('unit',u)
  v=z[u]
  norm=np.percentile(abs(v),98,(1,2),keepdims=True)
  if glob:norm=(1-glob)*norm+glob*np.percentile(abs(z),98,(0,2,3),keepdims=False)[:,None,None]
  ids=chars[np.clip((v/(norm+1e-16)*4.5+5).astype(int),0,9)]
  for r in ids.transpose(1,0,2):print(' '.join(''.join(row) for row in r))
'''
open('/work/dmap.py','w').write(src)
exec(src)
d=decode(bank(W,exp=.22),leak=.12)
z,k=descmaps(W,d)
mapbatch(z,k,[0,1,4,5,6,9,10,11],which=[0,1,2,3,6],step=2,n=17,glob=.5)
