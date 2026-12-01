# WHY: Run the source network on a zero input to see its logits (baseline).
import numpy as np

# We'll use EXECUTE to run the source network on a single input of all -2 (standardized zero pixel).
# The input shape is [3,64,64]. We'll create one such input.
# But we must submit via EXECUTE block? Actually, we can write an EXECUTE block in the next action.
# This is a python block, we can prepare the input file and then call EXECUTE.
# Wait, the instruction says: we can use EXECUTE by writing a special block. We'll do that next.
# Here we just prepare the input file.
input_data = np.full((1, 3, 64, 64), -2.0, dtype=np.float64)  # standardised pixel for pixel=0
np.save('/work/zero_input.npy', input_data)
print("Saved zero input")
