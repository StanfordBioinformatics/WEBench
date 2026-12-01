# WHY: Build additional candidates with class-head-derived weight salience and save their explicit layer maps for tensor-product correction.
from pathlib import Path
p=Path('/work/merge_refined.py').read_text()
p=p.replace("softness=.3,center_kernel=False,refine=True):",
"""softness=.3,center_kernel=False,refine=True,path_salience=True,
         rational=False,balance=True):""")
p=p.replace("merged={}\n    oldrec=None",
r'''# Squared path norms propagate only through retained weight tensors.
    for d in src:
        sal=(d['f2_W']**2).sum(0)
        v=d['f1_W'].reshape(len(sal),-1,16)
        sal=(v*v*sal[:,None,None]).sum((0,2))
        d['sal_c3']=np.sqrt(sal)
        for l,previous in [('c3','c2'),('c2','c1')]:
            sal=(d[l+'_W']**2*sal[:,None,None,None]).sum((0,2,3))
            d['sal_'+previous]=np.sqrt(sal)
    merged={}
    oldrec=None''')
p=p.replace("outs.append(np.linalg.norm(np.moveaxis(v,1,0).reshape(len(w),-1),axis=1))",
r'''outs.append(d['sal_'+l] if path_salience else
                        np.linalg.norm(np.moveaxis(v,1,0).reshape(len(w),-1),axis=1))''')
p=p.replace("g=gram(w,b,ch,sp)\n        nw,nb,oldrec,C,members",
r'''if rational and metric!='raw':
            hh,ww=w.shape[2:]
            dil=2 if l=='c3' else 1
            pos=np.array([(i*dil,j*dil) for i in range(hh) for j in range(ww)])
            dist=((pos[:,None]-pos[None,:])**2).sum(2)
            sp=.05*np.eye(hh*ww)+.95/np.sqrt(1+dist/(length if l=='c1' else 1.)**2)
        g=gram(w,b,ch,sp)
        if balance:
            border=len(ws[0])
            for sl in [slice(0,border),slice(border,None)]:
                out[sl]/=np.sqrt(np.sum(out[sl]**2*np.maximum(np.diag(g)[sl],1e-16)))
        nw,nb,oldrec,C,members''')
p=p.replace("allmaps.append(oldrec)", "allmaps.append((oldrec,C))")
p=p.replace("**{f'map{i}':m for i,m in enumerate(allmaps)}",
            "**{key:arr for i,(m,c) in enumerate(allmaps) for key,arr in [(f'map{i}',m),(f'encode{i}',c)]}")
p=p[:p.index("if __name__=='__main__':")]+r'''
if __name__=='__main__':
    make('path_spherical',softness=None)
    make('path_sparse',softness=1.)
    make('path_centered',softness=1.,center_kernel=True)
    make('path_rational',softness=1.,center_kernel=True,rational=True)
'''
Path('/work/merge_path.py').write_text(p)
exec(compile(p,'/work/merge_path.py','exec'))
