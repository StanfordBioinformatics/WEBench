# WHY: Analyze Pass 2, verify output decomposition from weights, and certify all finite counter gate regions.
import numpy as np
p=np.load('/work/pass_2.npz')
err=np.abs(p['source__outputs']-p['answer__outputs'])
print('PASS 2 maximum absolute error:',err.max())
print('Per output:',err.max(axis=(0,1)))
print('Per sequence:',err.max(axis=(1,2)))
print('RMS:',np.sqrt(np.mean(err**2)))
d=np.load('/work/canonical_source.npz')
m=np.load('/work/design_metadata.npz')
a=float(m['amplitude'])
hg=p['answer__state']; hs=p['source__state']/d['scale']
print('Automaton discrepancy:',np.abs(hs[:,:,m['auto']]-hg[:,:,:16]).max())
print('Carry discrepancies:',np.abs(hs[:,:,32]-hg[:,:,26]).max(),np.abs(hs[:,:,8]-hg[:,:,35]).max())
print('Counter-hold discrepancy:',np.max(np.abs(hs[:,:,0]+hs[:,:,25]-hs[:,:,36]-hs[:,:,39]-hg[:,:,41]/a)))

w=np.load('/work/answer.npz')
H=45
# Linear identities in source coordinates, derived solely from source weights.
M=np.zeros((45,42))
for i,orig in enumerate(m['auto']):
    M[i,orig]=1
M[26,32]=1; M[35,8]=1
for dest,terms in {
    38:{3:1,2:-1},39:{4:1,13:-1},
    40:{24:1,28:1,27:-1,7:-1},
    41:{0:1,25:1,36:-1,39:-1},
    42:{15:1,30:1,20:-1,19:-1}
}.items():
    for orig,coeff in terms.items():
        M[dest,orig]=a*coeff
assert np.array_equal(w['V']@M,d['V'])
assert np.array_equal(w['c'],d['c'])
print('Exact weight-level output decomposition: verified.')

# Full-domain separation certificate: affine gate inequalities only.
# Each region is an abstract integer counter code and event bit, not an input sequence.
Wh=w['W_hh']; Wi=w['W_ih']; bias=w['b_ih']+w['b_hh']
auto_map={int(orig):i for i,orig in enumerate(m['auto'])}
event1=[auto_map[j] for j in [1,10,17,18,22,23,29,33]]
for modulus,bits,terminal,pulse,event_units in [
    (85,m['bits1'],25,26,event1),(109,m['bits2'],34,35,[26])
]:
    counts=np.repeat(np.arange(modulus),2)
    events=np.tile(np.array([0,1]),modulus)
    codes=((counts[:,None]>>np.arange(7))&1).astype(float)
    terminals=(counts==modulus-1).astype(float)
    newcounts=(counts+events)%modulus
    nextcodes=((newcounts[:,None]>>np.arange(7))&1)
    margins=[]
    def affine(row):
        assert np.all(Wi[row]==0)
        allowed=set(map(int,bits))|{terminal}|set(event_units)
        assert all(int(j) in allowed for j in np.flatnonzero(Wh[row]))
        ec=Wh[row,event_units]
        assert np.all(ec==ec[0])
        return codes@Wh[row,bits]+terminals*Wh[row,terminal]+events*ec[0]+bias[row]
    for k,i in enumerate(bits):
        zlogit=affine(H+int(i))
        toggle=nextcodes[:,k]!=codes[:,k]
        margins.append(float(np.min(np.where(toggle,-zlogit,zlogit))))
        rlogit=affine(int(i))
        margins.append(float(np.min(np.where(codes[:,k]==0,rlogit,-rlogit))))
    terminal_r=affine(terminal)
    margins.append(float(np.min(np.where(counts==modulus-2,terminal_r,-terminal_r))))
    terminal_z=affine(H+terminal)
    margins.append(float(np.min(np.where(events==1,-terminal_z,terminal_z))))
    pulse_r=affine(pulse)
    carry=(counts==modulus-1)&(events==1)
    margins.append(float(np.min(np.where(carry,pulse_r,-pulse_r))))
    assert min(margins)>=64.0
    print(f'Modulo {modulus}: all {2*modulus} logical regions certified; minimum logit margin {min(margins)}.')

analog=np.array([36,37,38,39,40,41,42])
depth=np.array([1,2,3,4,2,3,3])
bounds=(np.abs(w['V'][:,analog])*a)@(depth*a*a/3)
print('Horizon-independent analytic tanh error bounds per output:',bounds)
np.savez('/work/verification_summary.npz',pass2_max=err.max(),per_output=err.max(axis=(0,1)),analytic_bounds=bounds)
