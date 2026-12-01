# WHY: Algebraically undo the source rescaling and label its components; this reads weights only.
import numpy as np
S=np.load('/work/source_weights.npz')
auto=[4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
pos=[11,7,48,30,47,19,50,18]
neg=[20,14,0,24,46,10,34,25]
scale=np.ones(52)
labels=[f'u{i}' for i in range(52)]
for j,i in enumerate(auto):
    scale[i]=2*abs(S['U'][i,0]);labels[i]=f'A{j}'
for chain,sign in [(pos,'D+'),(neg,'D-')]:
    scale[chain[0]]=abs(S['U'][chain[0],2])
    for prev,i in zip(chain,chain[1:]):scale[i]=S['W'][i,prev]*scale[prev]
    for j,i in enumerate(chain):labels[i]=f'{sign}{j+1}'
rest={2:(.125,'one'),36:(.0625,'start'),
      33:(.0625,'C139'),12:(2,'P139'),27:(16,'C69'),21:(2,'P69'),
      32:(2,'load0+'),13:(.5,'load0-'),1:(4,'store0+'),35:(.5,'store0-'),
      15:(.25,'load1+'),43:(4,'load1-'),38:(8,'store1+'),51:(16,'store1-'),
      8:(16,'load2+'),9:(1,'load2-'),29:(.0625,'store2+'),17:(.125,'store2-'),
      39:(16,'read+'),3:(.5,'read-')}
for i,(s,label) in rest.items():scale[i]=s;labels[i]=label
A=S['W']*scale[None,:]/scale[:,None]
B=S['U']/scale[:,None];b=S['b']/scale;V=S['V']*scale[None,:]
for i in auto+list(rest):
    terms=[f'{A[i,j]:g} {labels[j]}' for j in np.flatnonzero(A[i])]
    terms += [f'{B[i,j]:g} x{j}' for j in np.flatnonzero(B[i])]
    print(f'{labels[i]} (source {i}) = ReLU('+' + '.join(terms+[f'{b[i]:g}'])+')')
for j in range(4):
    print('OUTPUT',j,':',S['c'][j],'+',' + '.join(f'{V[j,i]:g} {labels[i]}' for i in np.flatnonzero(V[j])))
np.savez('/work/normalized_source.npz',A=A,B=B,b=b,V=V,c=S['c'],scale=scale,
         auto=np.array(auto),pos=np.array(pos),neg=np.array(neg),labels=np.array(labels))
