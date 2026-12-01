# WHY: weights-only structural analysis: rescale each unit by its power-of-two scale and print the normalized equations, to confirm my reading (automaton table, counters mod 55 / 176, delay line, registers, read-out coefficients)
import numpy as np
from fractions import Fraction as F
np.set_printoptions(linewidth=250, precision=6, suppress=True)
Wm, U, b, V, c = W['W'], W['U'], W['b'], W['V'], W['c']
n=48
auto = [i for i in range(n) if U[i,0]!=0]
print('auto units', auto, len(auto))
s = {}
for i in auto: s[i] = 2*abs(U[i,0])
hand = {1:1/16, 32:1, 30:16, 47:2, 21:4, 20:2, 9:4, 18:0.5, 37:1/8, 44:2, 3:8, 10:0.5, 27:4,
        34:8, 6:8, 7:16, 38:1/16, 0:16, 14:1, 15:1/8, 26:16, 33:1/8, 13:8, 2:8,
        19:1/4, 43:1/2, 24:4, 41:1/4, 5:8, 36:1/2, 28:1, 42:8}
s.update(hand)
assert sorted(s.keys())==list(range(n)), sorted(set(range(n))-set(s.keys()))
sv = np.array([s[i] for i in range(n)])
Wn = Wm*sv[None,:]/sv[:,None]
Un = U/sv[:,None]
bn = b/sv
Vn = V*sv[None,:]
names = {1:'P1',32:'C1',30:'C2',47:'P2',21:'const',20:'first',9:'pos0',18:'neg0',37:'pos1',44:'pos2',3:'pos3',10:'pos4',27:'pos5',
         34:'neg1',6:'neg2',7:'neg3',38:'neg4',0:'neg5',14:'gP1pos',15:'R1pos',26:'gP1neg',33:'R1neg',13:'gGpos6',2:'gGneg6',
         19:'gP2pos',43:'R2pos',24:'gP2neg',41:'R2neg',5:'gFpos',36:'R3pos',28:'gFneg',42:'R3neg'}
sym = {}
for i in auto:
    sym[i] = ('+' if U[i,0]>0 else '-')+('+' if U[i,1]>0 else '-')
    names[i] = 'e%d(%s)'%(i,sym[i])
for i in range(n):
    terms = []
    for j in np.nonzero(Wn[i])[0]:
        terms.append('%+g*%s'%(Wn[i,j], names[j]))
    for k in range(3):
        if Un[i,k]!=0: terms.append('%+g*x%d'%(Un[i,k],k))
    if bn[i]!=0: terms.append('%+g'%bn[i])
    print('%-10s (u%2d, s=%g) = relu( %s )'%(names[i], i, sv[i], ' '.join(terms)))
print()
for o in range(4):
    print('y%d = %g '%(o,c[o]) + ' '.join('%+g*%s'%(Vn[o,j], names[j]) for j in np.nonzero(Vn[o])[0]))
