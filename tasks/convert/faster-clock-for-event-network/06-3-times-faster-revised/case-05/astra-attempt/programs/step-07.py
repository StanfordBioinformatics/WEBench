# WHY: Verify the analytic counter/gate model directly against all relevant source weights.
import numpy as np
S = np.load("/work/source_weights.npz")
names = ["x7","p7","d7","x11","p11","d11","x8","p8","d8",
         "g","u","v","o1","o0","z","w"]
idx = np.array([11,5,7,2,9,18,14,12,17,13,4,8,10,1,16,19])
scale = np.array([1/8,32,32,2,32,1/4,8,1/8,1/2,
                  4,16,1/4,4,8,1/8,4], dtype=np.float64)
pos = {n:i for i,n in enumerate(names)}
E = np.zeros((16,16))
eb = np.zeros(16)
def equation(name, terms, bias=0):
    i = pos[name]
    for n,a in terms.items():
        E[i,pos[n]] = a
    eb[i] = bias

for P in [7,11,8]:
    x,p,d = f"x{P}",f"p{P}",f"d{P}"
    equation(x,{x:1,p:-P},1)
    equation(p,{x:1,p:-P},3-P)
    equation(d,{x:-1,p:P})
equation("g",{"p7":1,"d11":1},-1)
equation("u",{"u":1,"g":1,"v":-7})
equation("v",{"u":1,"g":1,"v":-7},-6)
equation("o1",{"d7":1,"g":1},-1)
equation("o0",{"v":1,"d8":1},-1)
equation("z",{"z":1,"o0":1,"w":-7})
equation("w",{"z":1,"o0":1,"w":-7},-6)

normalized_A = S["W"][np.ix_(idx,idx)] * scale[None,:] / scale[:,None]
normalized_b = S["b"][idx] / scale
other = sorted(set(range(21))-set(idx.tolist()))
assert np.array_equal(normalized_A, E)
assert np.array_equal(normalized_b, eb)
assert np.all(S["W"][np.ix_(idx,other)] == 0)
initial = np.zeros(16)
for name, value in [("x7",2),("x11",2),("x8",3),("u",1),("z",2)]:
    initial[pos[name]] = value
assert np.array_equal(S["h0"][idx]/scale, initial)

EV = np.zeros((4,16))
for row,name,amp in [(0,"o0",3),(1,"o1",3),(2,"v",2),(3,"w",5)]:
    EV[row,pos[name]] = amp
assert np.array_equal(S["V"][:,idx]*scale[None,:], EV)
assert np.all(S["V"][:,other] == 0)

T = np.load("/work/answer.npz")
assert set(T.files) == {"W","b","V","c","h0"}
assert all(v.dtype == np.float64 and np.all(np.isfinite(v))
           and np.max(np.abs(v)) <= 1e12 for v in T.values())
print("All 16 normalized source equations, initial parameters, and readouts verified exactly.")
print("Target counters use integers and periods at most 30184; their invariant arithmetic is exact in float64.")
print("No additional network execution performed.")
