# WHY: Tighten LP/MILP bounds on the domain slice where a selected concave cap is active.
# This is activation-region analysis from weights, independent of EXECUTE results.
from pathlib import Path
s=Path('/work/paired_milp.py').read_text()
s=s.replace('def build():','def build(region_cap=105, fraction=0.):')
start=s.index('    # LP relaxation of first layer, in original primitive-integer units.')
end=s.index('    for node in nodes:\n        if node[\'layer\']!=1: continue',start)
new=r'''
    # Outer polytope for the exact concave-cap region.
    k1=np.array(keys[0],float)
    low=k1[:,0]-np.abs(k1[:,1:]).sum(axis=1)
    up=k1[:,0]+np.abs(k1[:,1:]).sum(axis=1)
    alpha=up/(up-low)
    mat=np.vstack([np.c_[k1[:,1:],-np.eye(len(k1))],
                   np.c_[-alpha[:,None]*k1[:,1:],np.eye(len(k1))]])
    rhs=np.r_[-k1[:,0],alpha*(k1[:,0]-low)]
    bds=[(-1.,1.)]*16+[(0.,u) for u in up]
    region_key=np.array(keys[1][region_cap],float)
    assert np.all(region_key[17:]<=0)
    norm=max(1.,np.max(np.abs(region_key)))
    rmax=linprog(-region_key[1:]/norm,A_ub=mat,b_ub=rhs,bounds=bds,method='highs')
    assert rmax.success
    target=fraction*(region_key[0]-rmax.fun*norm)
    region_row=-region_key[1:]/norm
    region_rhs=(region_key[0]-target)/norm
    mat=np.vstack([mat,region_row]);rhs=np.r_[rhs,region_rhs]
    # Bound each first-layer preactivation over this entire cap region.
    xb=[]
    for j in range(16):
        obj=np.zeros(196);obj[j]=1.
        rlo=linprog(obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs')
        rhi=linprog(-obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs')
        assert rlo.success and rhi.success
        xb.append((max(-1.,rlo.fun-1e-7),min(1.,-rhi.fun+1e-7)))
    for node in nodes:
        if node['layer']!=0:continue
        key=np.array(node['key'],float)
        obj=np.r_[key[1:],np.zeros(180)]
        rlo=linprog(obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs')
        rhi=linprog(-obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs')
        assert rlo.success and rhi.success
        pad=1e-7*(1+sum(abs(key)))
        node['L']=key[0]+rlo.fun-pad;node['U']=key[0]-rhi.fun+pad
        node['S']=pow2(max(0.,node['U']))
    low=np.array([bycol[offs[0]+j]['L'] for j in range(180)])
    up=np.array([max(0.,bycol[offs[0]+j]['U']) for j in range(180)])
    mats=[];rhss=[]
    for j in range(180):
        row=np.r_[k1[j,1:],np.zeros(180)];row[16+j]=-1.
        mats.append(row);rhss.append(-k1[j,0])
        if up[j]<=0:continue
        a=1. if low[j]>=0 else up[j]/(up[j]-low[j])
        row=np.r_[-a*k1[j,1:],np.zeros(180)];row[16+j]=1.
        mats.append(row);rhss.append(a*(k1[j,0]-(0. if low[j]>=0 else low[j])))
    mats.append(region_row);rhss.append(region_rhs)
    mat=np.array(mats);rhs=np.array(rhss)
    bds=xb+[(0.,u) for u in up]
    print('Region cap',region_cap,'fraction',fraction,'first-layer stable',
          int(sum(up<=0)),int(sum(low>=0)),
          'input widths',np.array(xb)[:,1]-np.array(xb)[:,0],flush=True)
'''
s=s[:start]+new+s[end:]
s=s.replace("lbs=[-1.]*16;ubs=[1.]*16","lbs=[v[0] for v in xb];ubs=[v[1] for v in xb]")
needle="    lpA=sparse(rows,len(lbs));lpb=np.array(rh)"
s=s.replace(needle,"    rc,re=expr(region_key)\n    rows.append({j:-v/norm for j,v in re.items()});rh.append((rc-target)/norm)\n"+needle)
needle="    M=sparse(rows,len(lbs))"
s=s.replace(needle,"    rc,re=expr(region_key)\n    add({j:-v/norm for j,v in re.items()},(rc-target)/norm)\n"+needle)
s=s.replace("'/work/paired_model.pkl'","'/work/region_model.pkl'")
s=s.replace("method='highs')","method='highs',options={'threads':2})")
Path('/work/region_milp.py').write_text(s)
exec(compile(s,'/work/region_milp.py','exec'))
model=build(region_cap=105,fraction=0.)
