# WHY: Run the source network on random inputs to see the logits and activations.
# We need to stay within 16 samples per pass. 1 network x 16 inputs = 16 samples.
# Use the saved inputs file.
print("Running source on 16 random inputs...")
