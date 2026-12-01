
import numpy as np, pickle, math, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix, csr_matrix

def pow2(v):
    return float(2.**math.ceil(math.log2(max(1.,float(v)))))

def sparse(rows,n):
    rr=[];cc=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():
            if v:
                rr.append(i);cc.append(j);vv.append(float(v))
    return coo_matrix((vv,(rr,cc)),shape=(len(rows),n)).tocsr()

def combine(*terms):
    out={}
    for fac,row in terms:
        for j,v in row.items(): out[j]=out.get(j,0.)+fac*v
    return {j:v for j,v in out.items() if v}

def build(region_cap=105, fraction=0.):
    start=time.time()
    with open('/work/symbolic.pkl','rb') as f: data=pickle.load(f)
    with open('/work/alignment.pkl','rb') as f: al=pickle.load(f)
    keys=al['keys']; members=al['members']
    offs=[h['d'] for h in data['hist']]
    nodes=[]
    for l in range(3):
        for k,key in enumerate(keys[l]):
            if 'A' in members[l][k]:
                nodes.append(dict(col=offs[l]+k,layer=l,k=k,key=key))
    bycol={v['col']:v for v in nodes}
    # Exact check of the paired output identity.
    from fractions import Fraction
    yA=[Fraction(int(c),2**data['yq']['A']) for c in data['Y']['A'][0]]
    yB=[Fraction(int(c),2**data['yq']['B']) for c in data['Y']['B'][0]]
    for a,b,r,residual in al['pairs2']:
        yB[offs[1]+a]+=yB[offs[1]+b]/r
        yB[offs[1]+b]=0
    for a,b,r in al['pairs3']:
        yB[offs[2]+a]+=yB[offs[2]+b]/r
        yB[offs[2]+b]=0
    assert yA==yB, 'paired output identity failed'
    print('Paired output identity exact.',flush=True)
    # First-layer bounds.
    for node in nodes:
        if node['layer']!=0: continue
        key=node['key'];rad=sum(abs(v) for v in key[1:])
        node['L']=float(key[0]-rad);node['U']=float(key[0]+rad)
        node['S']=pow2(node['U'])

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
    rmax=linprog(-region_key[1:]/norm,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
    assert rmax.success
    target=fraction*(region_key[0]-rmax.fun*norm)
    region_row=-region_key[1:]/norm
    region_rhs=(region_key[0]-target)/norm
    mat=np.vstack([mat,region_row]);rhs=np.r_[rhs,region_rhs]
    # Bound each first-layer preactivation over this entire cap region.
    xb=[]
    for j in range(16):
        obj=np.zeros(196);obj[j]=1.
        rlo=linprog(obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
        rhi=linprog(-obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
        assert rlo.success and rhi.success
        xb.append((max(-1.,rlo.fun-1e-7),min(1.,-rhi.fun+1e-7)))
    for node in nodes:
        if node['layer']!=0:continue
        key=np.array(node['key'],float)
        obj=np.r_[key[1:],np.zeros(180)]
        rlo=linprog(obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
        rhi=linprog(-obj,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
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
    for node in nodes:
        if node['layer']!=1: continue
        row=np.array(node['key'],float)
        norm=max(1.,np.max(np.abs(row)))
        rlo=linprog(row[1:]/norm,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
        rhi=linprog(-row[1:]/norm,A_ub=mat,b_ub=rhs,bounds=bds,method='highs',options={'threads':2})
        assert rlo.success and rhi.success
        pad=1e-8*(1+abs(row[0])+np.abs(row[1:17]).sum()+np.abs(row[17:])@up)
        node['L']=row[0]+rlo.fun*norm-pad
        node['U']=row[0]-rhi.fun*norm+pad
        node['S']=pow2(max(0.,node['U']))
    # Tighter positive difference bounds conditional on cap A being active.
    gaps2={}
    for a,b,r,residual in al['pairs2']:
        assert r==1
        n=bycol[offs[1]+a]
        rr=np.array(residual,float)
        global_u=float(rr[17:]@up)
        cap=np.array(n['key'],float)
        norm=max(1.,np.max(np.abs(cap)))
        res=linprog(-rr[1:]/max(1.,np.max(rr)),A_ub=np.vstack([mat,-cap[1:]/norm]),
                    b_ub=np.r_[rhs,cap[0]/norm],bounds=bds,method='highs',options={'threads':2})
        if res.success:
            active_u=min(global_u,-res.fun*max(1.,np.max(rr))+1e-7*max(1.,global_u))
        else:
            active_u=global_u
        gaps2[a]=dict(a=a,b=b,residual=residual,L=0.,U=global_u,
                      gapL=0.,gapU=active_u,S=pow2(active_u))
    print('L2 bounds done; dead',sum(n['U']<=0 for n in nodes if n['layer']==1),
          'seconds',time.time()-start,flush=True)
    # A normalized two-layer LP relaxation to bound layer 3.
    columns={i+1:i for i in range(16)}
    scales={i+1:1. for i in range(16)}
    lbs=[v[0] for v in xb];ubs=[v[1] for v in xb]
    rows=[];rh=[]
    def expr(key,den=1.):
        return float(key[0])/den, {columns[j]:float(c)*scales[j]/den
                                  for j,c in enumerate(key) if j and c}
    for n in nodes:
        if n['layer']>=2: continue
        j=len(lbs);columns[n['col']]=j;scales[n['col']]=n['S']
        lbs.append(0.);ubs.append(max(0.,n['U'])/n['S'])
        c,e=expr(n['key'],n['S'])
        l,u=n['L']/n['S'],n['U']/n['S']
        rows.append(combine((1,e),(-1,{j:1.})));rh.append(-c)
        if u<=0: continue
        if l>=0:
            rows.append(combine((-1,e),(1,{j:1.})));rh.append(c)
        else:
            a=u/(u-l)
            rows.append(combine((-a,e),(1,{j:1.})));rh.append(a*(c-l))
    rc,re=expr(region_key)
    rows.append({j:-v/norm for j,v in re.items()});rh.append((rc-target)/norm)
    lpA=sparse(rows,len(lbs));lpb=np.array(rh)
    lpbounds=list(zip(lbs,ubs))
    for n in nodes:
        if n['layer']!=2: continue
        c,e=expr(n['key'])
        intL=c;intU=c
        for j,v in e.items():
            intL+=v*(lbs[j] if v>=0 else ubs[j])
            intU+=v*(ubs[j] if v>=0 else lbs[j])
        den=pow2(max(abs(intL),abs(intU)))
        obj=np.zeros(len(lbs))
        for j,v in e.items():obj[j]=v/den
        rlo=linprog(obj,A_ub=lpA,b_ub=lpb,bounds=lpbounds,method='highs',options={'threads':2})
        rhi=linprog(-obj,A_ub=lpA,b_ub=lpb,bounds=lpbounds,method='highs',options={'threads':2})
        assert rlo.success and rhi.success
        pad=1e-8*(1+abs(intL)+abs(intU))
        n['L']=c+rlo.fun*den-pad;n['U']=c-rhi.fun*den+pad
        n['S']=pow2(max(0.,n['U']))
    print('L3 bounds done; signs',[(l,sum(n['U']<=0 for n in nodes if n['layer']==l),
                                  sum(n['L']>=0 for n in nodes if n['layer']==l))
                                 for l in range(3)],
          'seconds',time.time()-start,flush=True)
    # Full paired-region MILP.
    columns={i+1:i for i in range(16)};scales={i+1:1. for i in range(16)}
    lbs=[v[0] for v in xb];ubs=[v[1] for v in xb];integrality=[0]*16
    for n in nodes:
        n['var']=len(lbs);columns[n['col']]=n['var'];scales[n['col']]=n['S']
        lbs.append(0.);ubs.append(max(0.,n['U'])/n['S']);integrality.append(0)
        if n['U']<=0:n['act']=(None,0.)
        elif n['L']>=0:n['act']=(None,1.)
        else:
            n['act']=(len(lbs),None)
            lbs.append(0.);ubs.append(1.);integrality.append(1)
    for a,g in gaps2.items():
        g['var']=len(lbs)
        lbs.append(g['gapL']/g['S']);ubs.append(g['gapU']/g['S']);integrality.append(0)
    gaps3={}
    for a,b,r in al['pairs3']:
        n=bycol[offs[2]+a]
        terms={}
        lo=hi=0.
        for a2,g in gaps2.items():
            c=n['key'][offs[1]+a2]
            if c:
                terms[g['var']]=float(c)*g['S']
                lo+=min(0.,float(c)*g['gapU'])
                hi+=max(0.,float(c)*g['gapU'])
        g=dict(a=a,b=b,ratio=r,L=lo,U=hi,gapL=lo,gapU=hi,
               S=pow2(max(abs(lo),abs(hi))),terms=terms,var=len(lbs))
        gaps3[a]=g
        lbs.append(lo/g['S']);ubs.append(hi/g['S']);integrality.append(0)
    rows=[];rh=[]
    def add(row,rhs):
        rows.append(row);rh.append(rhs)
    def actterm(row,coeff,act,rhs):
        j,v=act
        if j is None:return row,rhs-coeff*v
        row=dict(row);row[j]=row.get(j,0.)+coeff
        return row,rhs
    for n in nodes:
        j=n['var'];c,e=expr(n['key'],n['S'])
        n['ec']=c;n['er']=e
        lo,hi=n['L']/n['S'],n['U']/n['S']
        add(combine((1,e),(-1,{j:1.})),-c)
        if hi<=0:continue
        if lo>=0:
            add(combine((-1,e),(1,{j:1.})),c)
        else:
            row,rhs=actterm(combine((-1,e),(1,{j:1.})),-lo,n['act'],c-lo)
            add(row,rhs)
            row,rhs=actterm({j:1.},-hi,n['act'],0.)
            add(row,rhs)
    def add_pair(n,g,terms):
        j=g['var'];sd=g['S'];act=n['act']
        # McCormick inequalities for delta = activation_bit * preactivation_difference.
        l,u=g['L']/sd,g['U']/sd
        dr={k:v/sd for k,v in terms.items()}
        for row,coef,rhs in [
            ({j:1.},-u,0.),
            ({j:-1.},l,0.),
            (combine((1,{j:1.}),(-1,dr)),-l,-l),
            (combine((-1,{j:1.}),(1,dr)),u,u)]:
            row,rhs=actterm(row,coef,act,rhs);add(row,rhs)
        # Also enforce B's ReLU branch: gB=gA-delta >=0 and >= zA-d.
        add({n['var']:-1.,j:sd/n['S']},0.)
        row=combine((1,n['er']),(-1,{n['var']:1.}),(sd/n['S'],{j:1.}),
                    (-1/n['S'],terms))
        add(row,-n['ec'])
        # Active-conditional difference bound.
        row,rhs=actterm({j:1.},-g['gapU']/sd,act,0.);add(row,rhs)
        row,rhs=actterm({j:-1.},g['gapL']/sd,act,0.);add(row,rhs)
    for a,g in gaps2.items():
        terms={columns[j]:float(c)*scales[j]
               for j,c in enumerate(g['residual']) if j and c}
        add_pair(bycol[offs[1]+a],g,terms)
    for a,g in gaps3.items():add_pair(bycol[offs[2]+a],g,g['terms'])
    objective=np.zeros(len(lbs))
    for a,g in gaps2.items():objective[g['var']]=float(yA[offs[1]+a])*g['S']
    for a,g in gaps3.items():objective[g['var']]=float(yA[offs[2]+a])*g['S']
    rc,re=expr(region_key)
    add({j:-v/norm for j,v in re.items()},(rc-target)/norm)
    M=sparse(rows,len(lbs))
    result=dict(A=M,rhs=np.array(rh),lb=np.array(lbs),ub=np.array(ubs),
                integrality=np.array(integrality),gap=objective,nodes=nodes,
                gaps2=gaps2,gaps3=gaps3,columns=columns)
    with open('/work/region_model.pkl','wb') as f:pickle.dump(result,f)
    print('MILP',M.shape,'nonzeros',M.nnz,'binary',sum(integrality),
          'objective coefficient norm',sum(abs(objective)),
          'build seconds',time.time()-start,flush=True)
    return result

def solve(model,seconds=120,sign=1,threshold=1.1):
    from scipy.sparse import vstack
    A=model['A'];rhs=model['rhs']
    if threshold is not None:
        A=vstack([A,csr_matrix((-sign*model['gap']).reshape(1,-1))],format='csr')
        rhs=np.r_[rhs,-threshold]
    res=milp(c=-sign*model['gap'],integrality=model['integrality'],
             bounds=Bounds(model['lb'],model['ub']),
             constraints=LinearConstraint(A,-np.inf,rhs),
             options={'time_limit':seconds,'mip_rel_gap':0.01,'disp':True,
                      'threads':2})
    print('MILP status',res.status,res.message,flush=True)
    print('MILP objective',res.fun,'dual bound',getattr(res,'mip_dual_bound',None),flush=True)
    if res.x is not None:
        p=np.clip(res.x[:16],-1.,1.)
        np.save('/work/milp_candidate.npy',p.reshape(1,16))
        with open('/work/milp_result.pkl','wb') as f:pickle.dump(res,f)
        print('Saved MILP witness point.',p,flush=True)
    return res
