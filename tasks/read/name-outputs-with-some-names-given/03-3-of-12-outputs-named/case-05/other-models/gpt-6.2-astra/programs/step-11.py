# WHY: Rank conv3/conv4 channels by class-specific spatial weight products and report locations of their strongest terms.
exec(open('/work/rw.py').read()); exec(open('/work/inv.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=150)
d=decode(bank(W,.16),leak=.25)
for layer in [4,3]:
 z=d[layer]
 if layer==3: z=z[:,:,::2,::2]
 z=z-z.mean(0)
 print('layer',layer,'shape',z.shape)
 for u,row in enumerate(z):
  vmax=row.max((1,2)); ix=np.argsort(-vmax)[:6]
  print(u,[(int(i), tuple(map(int,np.unravel_index(row[i].argmax(),row[i].shape))),round(vmax[i]/row.std(),1)) for i in ix], 'by total', row.sum((1,2)).argsort()[-7:][::-1])
