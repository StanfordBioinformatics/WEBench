# WHY: Compare attention weights to the class directions at the pool, and backproject the standalone attention weight as a spatial reference.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/pic.py').read())
from scipy.ndimage import gaussian_filter
q=W['attn_q']
print('attention positive count, top/bottom and weights:',sum(q>0),np.argsort(q)[-10:],np.round(np.sort(q)[-10:],2),np.argsort(q)[:10],np.round(np.sort(q)[:10],2))
a=rev(W,leak=1)[6][:,:,0,0]
print('correlation of head direction with attention',np.corrcoef(a,q)[-1,:-1].round(2))
wt=bank(W,.16)
def just(x,leak):
 x=x.reshape(1,-1,1,1)
 for i in range(6,1,-1):
  x=np.maximum(x,0)+np.minimum(x,0)*leak
  x=pull(x,wt[i],s=2 if i==2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
  if i==4:x=np.repeat(np.repeat(x,2,2),2,3)/4
 return pull(np.maximum(x,0)+np.minimum(x,0)*leak,wt[1],s=2)
z=maps(low(np.concatenate([just(q,1),just(q,0.2)])))
z=(z+z[:,:,:,::-1])/2
ascii(z)
