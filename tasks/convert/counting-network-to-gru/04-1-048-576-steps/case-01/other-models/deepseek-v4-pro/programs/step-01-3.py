
But first, let's think about what we want to do. We need to create a GRU that mimics the source. We can analyze the source by running it on some test sequences via EXECUTE. We'll generate inputs and observe outputs and state. Since we can't run the source in Python, we must use EXECUTE to get activations. We can write a Python block to generate input sequences and save them to /work, then in an execute block, load them and run. Or we can provide inputs directly in the execute block.

Let's design a sequence to understand the source. We'll start with a short sequence (T=10) with simple x. We'll set x[0] and x[1] to constant values, x[2]=0. Then change them. We'll request outputs and state.

We need to know the exact format for EXECUTE. It says:
