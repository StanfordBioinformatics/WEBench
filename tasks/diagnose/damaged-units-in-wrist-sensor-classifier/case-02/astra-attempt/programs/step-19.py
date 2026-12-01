# WHY: Estimate the arithmetic cost of recovering an initialization seed from unchanged weights; inspect only local runtime capabilities.
import platform, time
print('architecture',platform.machine())
for mod in ['ctypes','mmap']:
    try:
        __import__(mod); print(mod,'available')
    except ImportError: print(mod,'unavailable')
def dependencies(n, found):
    if n in found: return
    found.add(n)
    if n>=624:
        for k in [n-227,n-624,n-623]: dependencies(k,found)
nodes=set(); dependencies(3192+624,nodes)
print('MT dependency nodes',len(nodes),'initial words',sum(n<624 for n in nodes),
      'max initial word',max(n for n in nodes if n<624),
      'recurrence nodes',sum(n>=624 for n in nodes))
print('initial indices',sorted(n for n in nodes if n<624))
npz=None
