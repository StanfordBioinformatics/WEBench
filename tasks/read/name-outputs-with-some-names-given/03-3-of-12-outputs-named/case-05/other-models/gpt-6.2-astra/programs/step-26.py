# WHY: Consolidate weight-only evidence for the proposed one-to-one identification, including comparisons within the white and dark groups.
exec(open('/work/rw.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/inv.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=160)
v=W['fc2_w']-W['fc2_w'].mean(0)
v=v@W['fc1_w'];v=v/np.linalg.norm(v,axis=1,keepdims=True)
print('unit      affinity: Pom,Wheat,Scot')
print((v@v[[7,8,11]].T).round(2))
d=decode(bank(W,.18),leak=.12)
z,k=descmaps(W,d,s=1.5)
def box(y,x,dy=6,dx=7):
 h,w=z.shape[-2:]
 yy,xx=np.meshgrid((np.arange(h)-(h-1)/2)*2,(np.arange(w)-(w-1)/2)*2,indexing='ij')
 v=np.exp(-.5*(((yy-y)/dy)**2+((abs(xx)-x)/dx)**2))
 return (z*v).sum((2,3))/v.sum()
# Same normalization for all reported locations
A=[box(y,x) for y,x in [(-20,0),(-8,0),(5,0),(18,0),(0,21)]]
sc=np.mean(np.stack(A)**2,axis=(0,1))**.5
for u in range(12):
 t=(np.stack(A)[:,u,:]/sc).T
 print(u, 'Y', t[0].round(1), 'warm',t[1].round(1),'texture',t[6].round(1))
