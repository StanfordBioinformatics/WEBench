# WHY: Load and analyze results from pass 12 (deblur_bias on smooth camera).
import numpy as np

data = np.load('/work/pass_12.npz', allow_pickle=True)
# The keys are something like "answer_deblur_bias__outputs" or similar.
print(list(data.keys()))
outputs = data[list(data.keys())[0]]
print("Shape:", outputs.shape)
print(outputs[:4])
