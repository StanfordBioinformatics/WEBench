# WHY: Construct a GRU analytically from the normalized source equations,
# using binary counters and merged signed sample-and-hold registers; no fitting or execution.
import numpy as np, json
w=np.load('/work/normalized.npz')
H=46; a=.5; A=np.arctanh(a); K=128.; scale=2.**-16
Wi=np.zeros((3*H,3)); Wh=np.zeros((3*H,H))
bi=np.zeros(3*H); bh=np.zeros(3*H)
Vo=np.zeros((4,H)); co=w['c'].copy()
bi[:H]=64.                     # reset gate defaults to exactly one
bi[H:2*H]=-64.                 # update gate defaults to exactly zero
autom=[5,16,33,36,17,19,23,37,24,32,29,42]
src=autom+[46,0]
m={j:i for i,j in enumerate(src)}
names=[f'source_binary_{j}' for j in src]
def gate(row, const, inputs=None, recurrent=None):
    Wi[row]=0.; Wh[row]=0.; bi[row]=K*const; bh[row]=0.
    if inputs is not None: Wi[row]=K*np.asarray(inputs)
    if recurrent:
        for j,v in recurrent.items(): Wh[row,j]=K*v
def merged(*terms):
    d={}
    for x in terms:
        for j,v in x.items():d[j]=d.get(j,0.)+v
    return d
# Automaton and startup constant/pulse: each normalized source value is 0 or 1.
for s,i in m.items():
    rec={m[int(j)]:w['W'][s,j]/a for j in np.flatnonzero(w['W'][s])}
    gate(i,w['b'][s]-.5,w['U'][s],rec)
    bh[2*H+i]=A
    Vo[:,i]=w['V'][:,s]/a
E={m[j]:1/a for j in [17,32,33,37,42]}
G={m[j]:1/a for j in [5,17,23,24,29,32,33,37,42]}
# Eight signed delay stages.
delay=list(range(14,22)); names += [f'delay_{j}' for j in range(8)]
Wi[2*H+delay[0],2]=scale
for i,j in zip(delay[1:],delay[:-1]): Wh[2*H+i,j]=1.
Vo[0,delay[7]]=-1/scale
# Gated ninth delay stage, representing source units 1 minus 44.
read=22; names+=['gated_read']
gate(read,-.5,recurrent=G)
Wh[2*H+read,delay[7]]=1.
Vo[:,read]=np.array([0,0,.5,1.5])/scale
# Counters store the source's unreduced integer C and its wrap pulse P.
bits1=list(range(26,32)); p1=32
bits2=list(range(33,41)); p2=41
def make_counter(bits,p,mod,event):
    count={j:(2.**k)/a for k,j in enumerate(bits)}
    gate(p,-(mod-.5),recurrent=merged(count,event,{p:-mod/a}))
    bh[2*H+p]=A
    for k,i in enumerate(bits):
        bh[2*H+i]=A
        Wh[2*H+i,i]=-A/a
        if k==0 and mod%2:
            # At the odd wrap state, replace the low bit by the current event.
            gate(i,-.5,recurrent=event)
            Wh[2*H+i,p]=A/a
            gate(H+i,.5,recurrent=merged({j:-v for j,v in event.items()},{p:-1/a}))
        elif k==0:
            # Even modulus: the low bit is already zero at a wrap.
            gate(H+i,.5,recurrent={j:-v for j,v in event.items()})
        else:
            gate(i,.5,recurrent={p:-1/a})
            lower={j:1/a for j in bits[:k]}
            carry_or_reset=merged(lower,event,{p:(k+1)/a})
            gate(H+i,k+.5,recurrent={j:-v for j,v in carry_or_reset.items()})
make_counter(bits1,p1,49,E)
make_counter(bits2,p2,136,{p1:1/a})
Vo[1,p1]=1/a
Vo[1,p2]=-1/a; Vo[3,p2]=-1/a
# Each hold overwrites only on the preceding pulse, otherwise z is exactly one.
holds=[23,24,25]
for i,p,d,v in [
    (23,m[0],delay[0],[0,0,-1,2]),
    (24,p1,delay[2],[0,.5,0,0]),
    (25,p2,delay[6],[1.5,.5,-2,0])]:
    gate(H+i,.5,recurrent={p:-1/a})
    Wh[2*H+i,d]=1.
    Vo[:,i]=np.asarray(v)/scale
names += ['hold_once','hold_counter1','hold_counter2']
names += [f'counter1_bit_{k}' for k in range(6)]+['counter1_pulse']
names += [f'counter2_bit_{k}' for k in range(8)]+['counter2_pulse']
names += [f'unused_{k}' for k in range(4)]
arrays=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=co)
np.savez('/work/answer.npz',**arrays)
json.dump(dict(names=names,source_map=m,delay=delay,read=read,holds=holds,
               bits1=bits1,p1=p1,bits2=bits2,p2=p2,a=a,K=K,scale=scale),
          open('/work/design.json','w'),indent=2)
print('tanh(atanh(.5)):',np.tanh(A))
print('sigmoid saturation:',(1+np.tanh(np.array([-64.,64.])/2))/2)
print('Units:',len(names), 'active:',42)
for k,v in arrays.items():print(k,v.shape,v.dtype,'max_abs',np.max(np.abs(v)))
print('Conservative analogue output-error bound:', 100*scale**2)
