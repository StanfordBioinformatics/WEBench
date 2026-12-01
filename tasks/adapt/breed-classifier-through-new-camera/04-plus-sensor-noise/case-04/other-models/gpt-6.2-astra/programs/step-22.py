# WHY: Diagnose the spatial support of the hinge carry by decomposing its weights into local DC and difference terms.
exec(open('/work/load3.py').read());exec(open('/work/proxy.py').read());exec(open('/work/carry.py').read())
esave=E.copy()
E=np.zeros_like(E)
E[:,:,1,1]=esave.sum((-1,-2))
d0,b0=do_carry(W['conv2_w'])
print('delta/conv2 norms centered and spatial',*(np.linalg.norm(y)/np.linalg.norm(W['conv2_w']) for y in [d0,delta-d0]))
print('change norm by conv2 input channel, normalized by source channel norm')
print(np.round(np.linalg.norm(delta.transpose(1,0,2,3).reshape(32,-1),axis=1)/np.linalg.norm(W['conv2_w'].transpose(1,0,2,3).reshape(32,-1),axis=1),2))
print('kernel norms of nominal centered gamma correction (sensor PSD model) relative to target')
fracerr=np.einsum('oi,ij,oj->o',U,Gr,U)/v0
print(np.round(np.sqrt(fracerr),2))
