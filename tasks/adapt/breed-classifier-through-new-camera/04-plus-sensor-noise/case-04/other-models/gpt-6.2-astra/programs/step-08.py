# WHY: Inspect the weight-only metric's allocation of kernel energy by frequency band and color subspace.
exec(open('/work/metric.py').read());exec(open('/work/spec.py').read())
vb=np.einsum('fkij,kij->fk',pows,Cband)
cs=np.einsum('ij,kjl,ml->kim',coldir,Cband,coldir)
cout=np.einsum('fkij,ki,kj->fk',pows, np.tile(coldir[0],(4,1))*np.sqrt(cs[:,0,0,None]),np.tile(coldir[0],(4,1))*np.sqrt(cs[:,0,0,None]))
print('filter   band powers      common-intensity power   allfilterDC direction sum')
for i in range(32):
    print(i, np.round(vb[i],2), round(cout[i].sum(),2),round(s[i].sum(),2))
