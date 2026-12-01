# WHY: Associate individual conv6 kernels with classes in head weight space, and summarize each kernel's separately backprojected motif.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/att.py').read())
np.set_printoptions(precision=1,suppress=True,linewidth=165)
wt=bank(W,.16)
v=poolseed(wt,W,ac=0,pre=.2)
# include weight alignment through the next lower bank to smooth affinity noise
w=W['conv6_w'].reshape(128,-1)
c=w@w.T
vv=v+.26*v@c/c.diagonal().mean()
vv=vv-vv.mean(0)
# deproject each conv6 filter without mixing the channel motifs together
d=decpool(wt,np.eye(128),leak=.15,cent=.6)
z,k=descmaps(W,d,s=1)
# compress the spatial region into local measurements
F=np.stack([z[:,j,6:18,14:32].mean((1,2)) for j in [0,1,2,6]]+
           [z[:,j,18:30,14:32].mean((1,2)) for j in [0,1,2,6]]+
           [z[:,j,30:40,14:32].mean((1,2)) for j in [0,1,2,6]],1)
F=zcol(F);np.savez('/work/ch6.npz',z=z,v=vv,F=F)
print('Each row: up(Y,R-B,G,AC), mid(...), down(...)')
for u in [0,2,3,4,5,6,9,10]:
 p=vv[u]-.7*np.max(np.delete(vv,u,axis=0),axis=0)
 idx=p.argsort()[-4:][::-1]
 print('unit',u,'kernels',idx,'rel affinity',p[idx].round(2))
 print(F[idx])
