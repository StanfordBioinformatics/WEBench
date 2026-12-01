# WHY: Write the GRU directly from the normalized transitions, binary modular-counter logic, and signed delay/register design.
import numpy as np
N=np.load('/work/normalized.npz')
nw,nu,nb,nv,c,autom=(N[k] for k in ('W','U','b','V','c','autom'))
H=51
K=2048.0
s=2.0**-16
wi=np.zeros((3*H,3))
wh=np.zeros((3*H,H))
bi=np.zeros(3*H)
bh=np.zeros(3*H)
v=np.zeros((4,H))
E=np.eye(H)
# By default r=1 and z=0, including on the otherwise unused rows.
bi[:H]=K
bi[H:2*H]=-K
def gate(i, kind, hcoef, bias, xcoef=None):
    row=i+{'r':0,'z':H}[kind]
    wh[row]=K*hcoef
    bi[row]=K*bias
    if xcoef is not None:
        wi[row]=K*xcoef
def bool_r(i, hcoef, bias, xcoef=None):
    # n = tanh(K*r) = r for saturated Boolean r
    gate(i,'r',hcoef,bias,xcoef)
    bh[2*H+i]=K

q=E[:16]
const=16
first=17
for j,i in enumerate(autom):
    # The integer transition affine form is <=1; a positive form equals 1.
    bool_r(j,nw[i,autom]@q+nw[i,2]*E[const],nb[i]-0.5,nu[i])
    v[:,j]=nv[:,i]
bi[2*H+const]=K
bool_r(first,-E[const],0.5)

def counter(bits,ready,pulse,M,inc):
    # inc, R=ready denote Boolean forms of the previous state.
    for j,i in enumerate(bits):
        lower=E[bits[:j]].sum(axis=0)
        # Load if inc and (R or all j lower bits on); otherwise keep.
        gate(i,'z',-lower-j*E[ready]-(j+1)*inc,2*j+0.5)
        gate(i,'r',-E[ready],0.5)
        # Load value: complement current bit if not terminal, else zero.
        wh[2*H+i,i]=-K
        bh[2*H+i]=K
    # If incrementing, the new residue is terminal exactly when the old is M-2.
    target=np.array([((M-2)>>j)&1 for j in range(len(bits))])
    bool_r(ready,(2*target-1)@E[bits],0.5-target.sum())
    gate(ready,'z',-inc,0.5)
    bool_r(pulse,inc+E[ready],-1.5)

p1,p2=27,36
counter(list(range(18,26)),26,p1,139,nw[33,autom]@q)
counter(list(range(28,35)),35,p2,69,E[p1])
v[:,p1]=nv[:,12]
v[:,p2]=nv[:,21]

D=list(range(37,45))  # D[0] at current input, D[7] delayed by seven
wi[2*H+D[0],2]=s
for prev,cur in zip(D,D[1:]):
    wh[2*H+cur,prev]=1
v[:,D[7]]=nv[:,18]/s
G=45
gate(G,'r',nw[39,autom]@q,-0.5)
wh[2*H+G,D[7]]=1
v[:,G]=nv[:,39]/s
# On load, copy the indicated previous signed tap. Otherwise z=1 exactly.
for i,trig,tap,src_plus in [(46,first,0,32),(47,p1,6,15),(48,p2,1,8)]:
    gate(i,'z',-E[trig],0.5)
    wh[2*H+i,D[tap]]=1
    v[:,i]=nv[:,src_plus]/s

params=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=v,c=c.copy())
assert all(np.isfinite(t).all() and np.max(np.abs(t))<=2**20 and t.dtype==np.float64 for t in params.values())
np.savez('/work/answer.npz',**params)
print('max coefficient by array:',{k:np.abs(t).max() for k,t in params.items()})
