# WHY: Implement spatial transposed weight products to summarize the class directions; no input is propagated through the classifier.
src = r'''
import numpy as np
def pull(x,w,s=1,d=1,group=1):
 b,o,h,l=x.shape
 oc,ic,kh,kw=w.shape; n=oc//group
 y=np.zeros((b,ic*group,(h-1)*s+(kh-1)*d+1,(l-1)*s+(kw-1)*d+1),np.float64)
 for i in range(kh):
  for j in range(kw):
   for g in range(group):
    v=x[:,g*n:(g+1)*n]
    z=(v.transpose(0,2,3,1)@w[g*n:(g+1)*n,:,i,j]).transpose(0,3,1,2)
    y[:,g*ic:(g+1)*ic,i*d:i*d+s*h:s,j*d:j*d+s*l:s]+=z
 return y

def rev(W,leak=0.05,center=True,inter=False,norm=0.,start=None):
 def gate(x):
  return np.maximum(x,0)+leak*np.minimum(x,0)
 def k(n):
  w=W[n+'_w']
  if norm:
   sc=w.reshape(len(w),-1).std(1)
   return w/(sc/sc.mean()).reshape((-1,)+(1,)*(w.ndim-1))**norm
  return w
 def c(x):
  return x-x.mean(0,keepdims=True) if center else x
 def act(x):
  return gate(c(x) if inter else x)
 d={}
 h=act(c(W['fc2_w'])) if start is None else start
 d[7]=h
 g=act(h@k('fc1'))
 x=g[:,:,None,None]
 d[6]=x
 for i in (6,5):
  x=act(pull(x,k('conv%d'%i)))
  d[i-1]=x
 y=pull(x,k('conv4'),group=4)
 y[:,:,1:-1,1:-1]+=x
 x=act(y)
 x=np.repeat(np.repeat(x,2,axis=2),2,axis=3)/4
 d[3]=x
 x=act(pull(x,k('conv3'),d=2))
 d[2]=x
 x=act(pull(x,k('conv2'),s=2))
 d[1]=x
 x=pull(x,k('conv1'),s=2)
 d[0]=x
 return d
def stats(W,d,frac=0.55):
 k=W['conv1_w']; a=d[1]
 def mid(x):
  h,w=x.shape[-2:]
  hy,wx=int((h-1)*frac/2),int((w-1)*frac/2)
  return x[:,:,h//2-hy:h//2+hy+1,w//2-wx:w//2+wx+1]
 m=mid(a).mean((2,3)); m=m/(m**2).mean()**.5
 lum=k.sum(1)
 features=np.stack([k.sum((2,3))[:,0],k.sum((2,3))[:,1],k.sum((2,3))[:,2],
       (lum-lum.mean((1,2),keepdims=True)).std((1,2)),
       abs(lum.sum(1)).mean(1),abs(lum.sum(2)).mean(1)],axis=1)
 t=m@features
 def stdz(z): return (z-z.mean(0))/(z.std(0)+1e-9)
 rgb=t[:,:3]; Y=rgb.mean(1); red=rgb[:,0]-rgb[:,2]; green=rgb[:,1]-(rgb[:,0]+rgb[:,2])/2
 # averaging signed directions, ratio with norms not calibrated
 return stdz(np.stack((Y,red,green,t[:,3],t[:,4],t[:,5]),axis=1))
'''
open('/work/rw.py','w').write(src)
exec(src)
np.set_printoptions(precision=1,suppress=True,linewidth=150)
for l,inter in [(1,False),(.05,False),(0,True)]:
 d=rev(W,leak=l,inter=inter)
 print('leak',l,'center before gate',inter,'central weight associations Y,warm,green,texture,vertical,horizontal')
 print(stats(W,d))
