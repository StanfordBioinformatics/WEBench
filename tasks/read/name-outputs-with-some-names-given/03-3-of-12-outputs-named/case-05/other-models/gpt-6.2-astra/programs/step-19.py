# WHY: Use Gram-direction alignment to moderate reverse gates, then inspect central and surrounding chroma/texture cues.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/att.py').read())
src=r'''
from scipy.fft import fft2,ifft2
from scipy.special import expit
def gram_prod(sp,d):
 n=sp.shape[0]
 b,c,h,w=d.shape
 # multiply the weight Gram operator by the spatial readback direction
 f=fft2(d.astype(np.float32),s=(n,n),axes=(2,3)).transpose(2,3,1,0)
 q=(sp@f).transpose(3,2,0,1)
 return ifft2(q,axes=(2,3)).real[:,:,:h,:w]
def sgdec(W,slope=1.5,mix=.13,ac=.3,ex=.1,sep=.1,cen=.15):
 wt=bank(W,ex,ex1=0.)
 d={};r={}
 def mod(v,j):
  Q=gram_prod(np.load('/work/sg%d.npy'%j),v)
  # RMS per-class with a floor below the peak to avoid emphasizing tiny terms at extremities
  def normalized(T):
   s=np.mean(T*T,axis=1,keepdims=True)
   return T/(s+.28*np.max(s,(2,3),keepdims=True)+1e-24)**.5
  a=(1-mix)*normalized(Q)+mix*normalized(v)
  # skip block has positive input offset
  g=expit(slope*a+(.7 if j==4 else -.10))
  r[j]=Q
  return v*g
 B=wt[8]
 F=wt[7]
 C=np.load('/work/sgfc.npy')
 K=F@C@F.T
 h=B*expit(slope*unitr(B@K))
 v=rebase((h-cen*h.mean(0))@F,sep,rel=.3)
 v=unitr(v)+ac*unitr(W['attn_q'][None])
 for j in range(6,0,-1):
  if j==6:x=v[:,:,None,None]
  else:x-=cen*x.mean(0)
  x=mod(x,j)
  d[j]=x
  x=pull(x,wt[j],s=2 if j<=2 else 1,d=2 if j==3 else 1,group=4 if j==4 else 1)
  if j==4:x=np.repeat(np.repeat(x,2,2),2,3)/4
 d[0]=x
 return d,r
'''
open('/work/sd.py','w').write(src);exec(src)
d,r=sgdec(W)
z,k=descmaps(W,d,s=1.5)
np.set_printoptions(precision=1,suppress=True,linewidth=140)
print('central mean:',k)
print(zcol(z[:,:,12:35,14:32].mean((2,3))))
mapbatch(z,k,[0,4,5,6,9,10],which=[0,1,2,6],step=2,n=15,glob=.3)
