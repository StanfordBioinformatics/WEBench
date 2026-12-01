
def low(z,s=2.8,zoom=4,n=17):
 z=gaussian_filter(z,(0,0,s,s))
 h,l=z.shape[-2:]; i=h//2; j=l//2
 return z[:,:,i-(n//2)*zoom:i+(n//2)*zoom+1:zoom,j-(n//2)*zoom:j+(n//2)*zoom+1:zoom]
def maps(z):
 R,G,B=z[:,0],z[:,1],z[:,2]
 return np.stack([R+G+B,R-B,G-(R+B)/2],axis=1)
def ascii(z,cscale=False):
 cs=' .:-=+*#%@'
 def pic(v,scale=None):
  scale=scale or np.percentile(abs(v),98)+1e-10
  return [''.join(cs[i] for i in row) for row in np.clip((v/scale*4.5+5).astype(int),0,9)]
 for u,row in enumerate(z):
  print('unit',u,'means',row.mean((1,2)).round(2))
  for t in zip(*(pic(v, np.percentile(abs(z[:,j]),98) if cscale else None) for j,v in enumerate(row))): print('   '.join(t))
