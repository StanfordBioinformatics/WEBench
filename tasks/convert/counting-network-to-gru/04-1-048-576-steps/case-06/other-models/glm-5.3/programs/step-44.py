# WHY: Read the FSM transitions from the decoded unit recurrences: state one-hot
# on 16 units. Use the recurrences to compute the transition table algebraically.
import numpy as np, itertools
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
def step(h, x0, x1):
    o = {}
    o[1]  = max(h[5]/16+h[9]/16+h[14]/16+h[35]/2-(x0+x1)/32-1/16, 0)
    o[5]  = max(h[17]*2+h[18]/8+h[29]/8+h[33]*8+(x0-x1)/2-1, 0)
    o[35] = max(h[17]/4+h[18]/64+h[29]/64+h[33]-(x0+x1)/16-1/8, 0)
    o[33] = argument = max(h[1]*2+h[10]/64-h[12]*2+h[22]/2+h[23]/128-(x0-x1)/16, 0)
    return o
print("skip")
