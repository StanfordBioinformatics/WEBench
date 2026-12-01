# WHY: Construct the requested certificate by exact dyadic algebra and interval bounds, without evaluating inputs.
from pathlib import Path
Path('/work/symbolic.py').write_text(r'''
import numpy as np, math, pickle, time
from fractions import Fraction

def dyadic_int(a, exponent=None):
    ratios = [float(v).as_integer_ratio() for v in a.flat]
    if exponent is None:
        exponent = max(q.bit_length()-1 for p,q in ratios)
    out = np.array([p << (exponent-(q.bit_length()-1)) for p,q in ratios], dtype=object).reshape(a.shape)
    return out, exponent

def run():
    W = dict(np.load('/work/weights_copy.npz'))
    kinds = {n:np.zeros((3,256), dtype=np.float64) for n in 'AB'}
    groups = {n:np.zeros((3,256), dtype=np.float64) for n in 'AB'}
    scales = {n:np.ones((3,256), dtype=np.float64) for n in 'AB'}
    H = {n:np.zeros((16,17), dtype=object) for n in 'AB'}
    for n in 'AB':
        for i in range(16): H[n][i,i+1] = 1
    hexp = 0
    bounds = [(Fraction(1),Fraction(1))] + [(Fraction(-1),Fraction(1))]*16
    variables = [('const',)] + [('x',i) for i in range(16)]
    history = []
    def getbounds(row, exp=0):
        lo = Fraction(0); hi = Fraction(0)
        for c,(l,u) in zip(row,bounds):
            if c > 0: lo += c*l; hi += c*u
            elif c < 0: lo += c*u; hi += c*l
        return lo/(1<<exp), hi/(1<<exp)
    for l in range(1,4):
        t=time.time()
        we = max(dyadic_int(W[n+'_'+s+str(l)])[1] for n in 'AB' for s in ('W','b'))
        zexp = hexp+we
        Z={}
        for n in 'AB':
            wi,_=dyadic_int(W[n+'_W'+str(l)],we)
            bi,_=dyadic_int(W[n+'_b'+str(l)],we)
            Z[n]=wi@H[n]
            Z[n][:,0] += bi*(1<<hexp)
        canonical={}; definitions=[]; ubounds=[]; unit_bounds={}
        gcds={n:np.zeros(256,dtype=object) for n in 'AB'}
        old_dim=len(bounds)
        for n in 'AB':
            unit_bounds[n]=[]
            for i,z in enumerate(Z[n]):
                lo,hi=getbounds(z,zexp)
                unit_bounds[n].append((lo,hi))
                if hi<=0: kinds[n][l-1,i]=0
                elif lo>=0: kinds[n][l-1,i]=1
                else:
                    kinds[n][l-1,i]=2
                    d=math.gcd(*z)
                    assert d>0
                    key=tuple(int(c//d) for c in z)
                    if key not in canonical:
                        k=len(canonical)
                        assert k<512
                        canonical[key]=k
                        definitions.append(key)
                        ubounds.append(max(Fraction(0),getbounds(key)[1]))
                    k=canonical[key]
                    s=Fraction(d,1<<zexp)
                    sf=float(s)
                    assert Fraction(sf)==s and 1e-12<=sf<=1e12, (l,n,i,s)
                    groups[n][l-1,i]=k
                    scales[n][l-1,i]=sf
                    gcds[n][i]=d
        newdim=old_dim+len(canonical)
        H={}
        for n in 'AB':
            H[n]=np.zeros((256,newdim),dtype=object)
            for i in range(256):
                kind=kinds[n][l-1,i]
                if kind==1: H[n][i,:old_dim]=Z[n][i]
                elif kind==2:
                    H[n][i,old_dim+int(groups[n][l-1,i])]=gcds[n][i]
        history.append(dict(Z=Z,zexp=zexp,definitions=definitions,ubounds=ubounds,
                            old_dim=old_dim,unit_bounds=unit_bounds))
        bounds += [(Fraction(0),u) for u in ubounds]
        variables += [('g',l,k) for k in range(len(ubounds))]
        hexp=zexp
        print('layer',l,'groups',len(canonical),'denominator exponent',hexp,
              'counts',{n:np.bincount(kinds[n][l-1].astype(int),minlength=3).tolist() for n in 'AB'},
              'seconds',round(time.time()-t,2),flush=True)
    oe=max(dyadic_int(W[n+'_'+s+'4'])[1] for n in 'AB' for s in ('W','b'))
    outputs={}
    for n in 'AB':
        wi,_=dyadic_int(W[n+'_W4'],oe)
        bi,_=dyadic_int(W[n+'_b4'],oe)
        outputs[n]=(wi@H[n])[0]
        outputs[n][0] += int(bi[0])*(1<<hexp)
    diff=outputs['A']-outputs['B']
    nz=np.flatnonzero(diff)
    print('output difference terms',len(nz),'denominator exponent',oe+hexp,flush=True)
    for j in nz[:80]:
        print(variables[j],Fraction(int(diff[j]),1<<(oe+hexp)),flush=True)
    data=dict(kinds=kinds,groups=groups,scales=scales,history=history,H=H,hexp=hexp,
              bounds=bounds,variables=variables,outputs=outputs,out_exp=oe+hexp,diff=diff)
    with open('/work/symbolic.pkl','wb') as f: pickle.dump(data,f)
    answer=dict(verdict=np.array([float(len(nz)==0)]),x=np.zeros(16))
    for n,p in [('A','a'),('B','b')]:
        for field,source in [('kind',kinds),('group',groups),('scale',scales)]:
            answer[p+'_'+field]=source[n]
    np.savez('/work/answer.npz',**answer)
if __name__=='__main__': run()
''')
exec(compile(Path('/work/symbolic.py').read_text(),'/work/symbolic.py','exec'))
