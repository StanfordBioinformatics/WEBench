# WHY: Compare finite-support and unlimited-support linear kernel projections in the stationary interior metric.
exec(open('/work/metric.py').read());exec(open('/work/spec.py').read());exec(open('/work/grams.py').read())
F=ff.transpose(2,3,0,1)
Sxq=spec@M.T*H[:,:,None,None]
Sqq=M@spec@M.T*H[:,:,None,None]**2+np.diag(nu)
proj=Sxq@np.linalg.solve(Sqq,Sxq.transpose(0,1,3,2))
vin=np.einsum('yxoc,yxcd,yxod->o',F,spec,F.conj(),optimize=True).real/(K*K)
vp=np.einsum('yxoc,yxcd,yxod->o',F,proj,F.conj(),optimize=True).real/(K*K)
print('interior unlimited-support length fraction',np.round(np.sqrt(vp/vin),3))
print('interior/with-boundary source norm',np.round(np.sqrt(vin/np.einsum('oi,ij,oj->o',ww,Gpp,ww)),3))
