# WHY: Verify the one parent-RNG candidate against fully specified sampling sequences, rather than assuming a raw-word coincidence identifies the training set.
import random
parent=540223
target=717662640
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
r=random.Random(parent)
pp=r.sample(range(7),4)
print("Selected pairs",pp,"MT position after pair selection",r.getstate()[1][-1])
side=[r.randrange(2) for _ in range(4)]
print("Sides",side,"MT position after sides",r.getstate()[1][-1])
print("Absent under this parent",[pairs[p][b] for p,b in zip(pp,side)])
state=r.getstate()
print("Next 12 raw words:",[r.getrandbits(32) for _ in range(12)])
for low,high in [(0,10**9),(1,10**9),(0,2**31),(1,2**31),
                 (1,2**31+1),(0,2**32),(1,2**32),(1,2**32+1)]:
    r.setstate(state)
    result=r.randrange(low,high)
    print("Bounds",low,high,"draw",result,"MATCH",result==target)
