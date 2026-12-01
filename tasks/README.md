# All tasks

There are 81 task groups in 10 categories. A task group is one task, often in several versions that each change one thing. Open a task group to read what the task is, what happened, and every conversation. The benchmark consists of 210 versions (tasks) in 56 of these task groups; *In the benchmark* gives their number for each group. *Counted* passes and failures are the results that are scored (1,218 passes and 243 failures in all; see [`../RESULTS.md`](../RESULTS.md)). The other versions are kept here and are not scored.

## Construct

The solver must build a network from a description.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Predict a classifier's answer on a darkened photo](construct/answer-on-a-darkened-photo/README.md) | Build a small network that looks at a normal photo and predicts what a given classifier would say about its darkened version. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Implement a bounded arithmetic program as a network](construct/arithmetic-program-as-a-network/README.md) | Write a recurrent network that reproduces a fully specified arithmetic program, step by step, on sequences of numbers. | 1 | 1 | 5 | 5 | 0 | 5 | 0 |
| [Implement the arithmetic program in an unusual network](construct/arithmetic-program-in-an-unusual-network/README.md) | Write a recurrent network with zig-zag units, instead of standard ones, that reproduces a fully specified arithmetic program. | 1 | 1 | 5 | 5 | 0 | 5 | 0 |
| [Flag breeds that two classifiers both rank highly](construct/breeds-two-classifiers-both-rank-highly/README.md) | Build a small network that flags, for each photo, the breeds that two given classifiers both place in their top three. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Build a cat-versus-horse classifier from scratch](construct/cat-versus-horse-from-scratch/README.md) | Write every weight of a small image classifier that tells cats from horses, without seeing a single photo. | 1 | 0 | 1 | 0 | 1 | 0 | 0 |
| [Build a cat-versus-horse classifier with unusual layers](construct/cat-versus-horse-with-unusual-layers/README.md) | Write every weight of a cat-versus-horse image classifier whose layers use unusual functions, without seeing a single photo. | 1 | 0 | 1 | 0 | 1 | 0 | 0 |
| [Predict a classifier's favorite among ten breeds](construct/favorite-among-ten-breeds/README.md) | Build a small network that predicts which of ten chosen breeds a larger classifier scores highest on each photo. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Build a network of clocks and events](construct/network-of-clocks-and-events/README.md) | Write a small self-running network whose four outputs follow a given program of counters and events exactly, within a limit on its size. | 7 | 7 | 35 | 35 | 0 | 35 | 0 |
| [Build a network that follows a state machine](construct/network-that-follows-a-state-machine/README.md) | Turn a given state machine into the weights of a recurrent network that accepts or rejects every possible input word correctly. | 5 | 5 | 25 | 25 | 0 | 25 | 0 |
| [Give a breed classifier new labels](construct/new-labels-for-a-breed-classifier/README.md) | Write a new final layer for a 20-breed photo classifier so that it predicts a new set of classes, without any photos. | 8 | 4 | 80 | 39 | 41 | 14 | 20 |
| [Build a photo classifier from a description](construct/photo-classifier-from-a-description/README.md) | Write every weight of a small image classifier for two named classes, such as cat and horse, without any photos. | 2 | 2 | 30 | 5 | 25 | 5 | 2 |
| [Run a state machine in fewer steps](construct/state-machine-in-fewer-steps/README.md) | Turn a state machine into a recurrent network that uses only one repeated step per input bit and fewer units. | 3 | 3 | 15 | 15 | 0 | 15 | 0 |

## Read

The solver must find a fact hidden in a network.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Find breed confusions with example photos](read/breed-confusions-with-example-photos/README.md) | For each of eight breeds, say which output a deliberately confused photo classifier favours, using a handful of labelled example photos. | 5 | 5 | 50 | 25 | 25 | 18 | 24 |
| [Find breed confusions without any photos](read/breed-confusions-without-photos/README.md) | For each of eight breeds, say which output a deliberately confused photo classifier favours, with no photos to test on. | 7 | 7 | 61 | 34 | 27 | 32 | 23 |
| [Identify four breeds missing from training](read/breeds-missing-from-training/README.md) | From a photo classifier's image-processing layers alone, say which 4 of 14 listed breeds it was never trained on. | 2 | 0 | 10 | 1 | 9 | 0 | 0 |
| [Recover the input statistics behind stored constants](read/input-statistics-behind-stored-constants/README.md) | Work out the statistics of the inputs a network was built for, using only the averages and spreads stored inside it. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |
| [Find a network's largest output](read/largest-output-of-a-deep-network/README.md) | Find the largest value a deep network can output over an allowed range of inputs, and an input that produces it. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |
| [Name every output when some names are given](read/name-outputs-with-some-names-given/README.md) | Work out which of 12 pet breeds each output of a photo classifier stands for, when only some outputs come with their breed name. | 4 | 4 | 43 | 15 | 28 | 15 | 14 |
| [Name all twelve shuffled outputs](read/name-twelve-shuffled-outputs/README.md) | Work out which of 12 pet breeds each output of a photo classifier stands for, with no output named in advance. | 2 | 0 | 10 | 4 | 6 | 0 | 0 |
| [Find how often four signals repeat](read/repeat-periods-of-four-signals/README.md) | Read from the weights of a small self-running network exactly how many steps each of its four outputs takes to repeat. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |

## Diagnose

The solver must find what is wrong with a network.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Restore damaged units in a clothing classifier](diagnose/damaged-units-in-clothing-classifier/README.md) | Find the three overwritten internal units of a clothing classifier and rebuild their weights without any training pictures. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Restore damaged units in a wrist-sensor classifier](diagnose/damaged-units-in-wrist-sensor-classifier/README.md) | Find the three overwritten internal units of a network that recognises people from wrist-sensor recordings, and rebuild their weights. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Identify which breed labels were merged](diagnose/merged-breed-labels/README.md) | Say which breed labels were merged during a short, faulty round of extra training of a photo classifier, from its weights alone. | 6 | 6 | 60 | 52 | 8 | 52 | 6 |
| [Tell a label merge from a decoy](diagnose/merged-labels-with-a-decoy/README.md) | Say which breed labels were merged in faulty extra training, when a harmless training quirk can leave a similar trace. | 4 | 4 | 40 | 32 | 8 | 32 | 6 |
| [Identify three breeds a classifier forgot](diagnose/three-forgotten-breeds/README.md) | Find which 3 of 16 breeds a photo classifier was made to forget by retraining one of its layers. | 4 | 4 | 48 | 18 | 30 | 15 | 1 |
| [Find two forgotten breeds and repair the classifier](diagnose/two-forgotten-breeds-with-repair/README.md) | Find which 2 of 12 breeds a photo classifier was made to forget, and repair its final layer so it recognises them again. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Find units a network can lose](diagnose/units-a-network-can-lose/README.md) | Say exactly which internal units of a network can be switched off, alone or in pairs, without ever changing its output. | 3 | 2 | 15 | 15 | 0 | 9 | 0 |

## Verify

The solver must check whether a claim about a network is true.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Prove two networks agree or show a difference](verify/do-two-networks-agree/README.md) | Decide whether two networks always give the same output, and back the answer with a checkable proof or a concrete counterexample. | 6 | 3 | 30 | 30 | 0 | 15 | 0 |
| [Predict which edits improve recognition of a breed](verify/which-edits-help-a-breed/README.md) | Judge ten proposed edits to a photo classifier: does each one make it recognize more photos of a named breed? | 8 | 3 | 80 | 79 | 1 | 30 | 0 |
| [Decide which proposed repairs work on real photos](verify/which-repairs-work-on-photos/README.md) | Judge ten candidate repairs of a damaged photo classifier: which ones bring its accuracy close enough to the healthy classifier? | 11 | 4 | 110 | 11 | 99 | 2 | 25 |

## Repair

The solver must fix a damaged network.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Repair a breed classifier trained on wrong names](repair/classifier-trained-on-wrong-names/README.md) | Repair a 12-breed photo classifier whose last layers were trained further on photos that carried the wrong breed names. | 9 | 5 | 84 | 27 | 57 | 12 | 31 |
| [Rebuild four erased units in a wrist-sensor classifier](repair/erased-units-in-wrist-sensor-classifier/README.md) | Restore four erased internal units of a network that recognises 40 people from wrist-sensor recordings. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Rebuild overwritten units using intact counterparts](repair/rebuild-overwritten-units-from-twins/README.md) | Restore the overwritten units of a network, using the fact that the original treated certain reorderings of its inputs alike. | 8 | 7 | 43 | 43 | 0 | 34 | 0 |
| [Turn off one feature when a rule fires](repair/switch-off-feature-when-rule-fires/README.md) | Rebuild a small network so that one chosen internal feature is switched off on exactly the inputs that satisfy a stated rule. | 5 | 5 | 25 | 25 | 0 | 25 | 0 |
| [Undo progressively longer training on wrong labels](repair/undo-longer-training-on-wrong-labels/README.md) | Repair a 12-breed photo classifier whose last layers were trained further on wrongly named photos, for longer and longer. | 5 | 5 | 50 | 13 | 37 | 13 | 23 |

## Edit

The solver must change one behaviour without breaking others.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Apply a list of edits in priority order](edit/apply-rules-in-priority-order/README.md) | Rebuild a small network so that a prioritized list of pattern rules overrides its output and nothing else changes. | 3 | 3 | 15 | 15 | 0 | 15 | 0 |
| [Make a cat-or-dog classifier call pugs cats](edit/call-one-dog-breed-a-cat/README.md) | Make a cat-versus-dog photo classifier call one dog breed, such as the Pug, a cat while every other answer stays. | 2 | 1 | 12 | 0 | 12 | 0 | 4 |
| [Change the output only on listed bit strings](edit/change-outputs-on-listed-inputs/README.md) | Change a small network's output on a few listed strings of 0s and 1s and keep its output on every other string. | 5 | 0 | 25 | 25 | 0 | 0 | 0 |
| [Change the prediction for one named breed](edit/change-prediction-for-one-breed/README.md) | Make a four-way cat-and-dog classifier give one named breed a different answer without changing its answers for any other breed. | 4 | 4 | 40 | 21 | 19 | 19 | 6 |
| [Redirect several breeds to their named partners](edit/redirect-breeds-to-lookalike-partners/README.md) | Rewrite the output layer of a 20-breed classifier so that photos of some breeds are named as their look-alike partner breeds. | 2 | 2 | 20 | 5 | 15 | 4 | 10 |
| [Redirect one footwear class and preserve the others](edit/redirect-one-footwear-class/README.md) | Make a clothing classifier rename one kind of shoe, although it was trained to treat that shoe and another as one class. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |

## Compress

The solver must make a network smaller while keeping its quality.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Make a breed classifier ten times smaller](compress/breed-classifier-ten-times-smaller/README.md) | The solver must copy the behavior of a 12-breed photo classifier into a prescribed network with about ten times fewer numbers, without photos. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Compress a digit encoder and keep its uncertainty](compress/compress-digit-encoder-keep-uncertainty/README.md) | The solver must squeeze the first layer of a digit-image encoder through a narrow bottleneck while keeping the encoder's outputs and their uncertainty. | 4 | 4 | 40 | 25 | 15 | 25 | 13 |
| [Remove most channels from a pet-photo classifier](compress/remove-channels-from-pet-classifier/README.md) | The solver must cut a layer of a 37-breed pet-photo classifier from 128 channels to as few as 12 without seeing any photo. | 5 | 5 | 50 | 50 | 0 | 50 | 0 |
| [Shrink a clothing classifier's middle layer](compress/shrink-clothing-classifier-middle-layer/README.md) | The solver must replace the middle layer of a clothing-image classifier by one that passes through only six numbers, keeping its predictions. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Shrink a clothing classifier with a wavy activation](compress/shrink-clothing-classifier-wavy-activation/README.md) | The solver must replace the middle layer of an unusual clothing-image classifier by a much narrower one, keeping its answers and its confidence. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Shrink a layer using its stored statistics](compress/shrink-layer-using-stored-statistics/README.md) | The solver must squeeze one layer through a 12-number bottleneck so outputs barely change on hidden inputs whose distribution it must first work out. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |
| [Shrink part of a next-character predictor](compress/shrink-next-character-predictor-layer/README.md) | The solver must replace one layer of a small text model by a much narrower one without changing its next-character predictions. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Make a smaller network produce the same events](compress/smaller-event-timing-network/README.md) | The solver gets a hand-built network that emits timed pulses and must write a much smaller network with exactly the same outputs. | 8 | 4 | 40 | 40 | 0 | 20 | 0 |
| [Replace three photo classifiers with one small network](compress/three-classifiers-into-one-small-network/README.md) | The solver must reproduce the combined answers of three 10-breed photo classifiers with one prescribed network about twenty times smaller, without photos. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |

## Convert

The solver must rewrite a network in a different form.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Replace a classifier's ReLU units with absolute-value units](convert/absolute-value-classifier-head/README.md) | Rewrite the last part of a photo classifier, built from ReLU units, using only a limited number of absolute-value units, keeping its breed scores. | 7 | 6 | 70 | 69 | 1 | 52 | 0 |
| [Rewrite a hand-built sequence network as a GRU](convert/counting-network-to-gru/README.md) | Write a GRU that reproduces the outputs of a hand-built recurrent ReLU network at every step of very long input sequences. | 4 | 4 | 40 | 40 | 0 | 40 | 0 |
| [Rewrite a signal network for even-odd samples](convert/even-odd-signal-network/README.md) | Rewrite a network that filters a time signal so that it works on a repacked signal holding even and odd time steps side by side. | 1 | 1 | 5 | 5 | 0 | 5 | 0 |
| [Rewrite a sine-based signal network for even-odd samples](convert/even-odd-signal-network-sine-units/README.md) | Rewrite a signal network with sine and cosine units for a repacked signal that holds even and odd time steps side by side. | 1 | 1 | 5 | 5 | 0 | 5 | 0 |
| [Make a network's clock run faster](convert/faster-clock-for-event-network/README.md) | Write a small network that produces the outputs of a hand-built clockwork network several times faster, exactly, over a long run. | 8 | 4 | 40 | 40 | 0 | 20 | 0 |
| [Rebuild an image classifier with wave-shaped units](convert/image-classifier-with-wave-units/README.md) | Rewrite a small image classifier so that smooth wave-shaped units replace its ReLU units, while its outputs on real images stay nearly the same. | 2 | 2 | 10 | 10 | 0 | 10 | 0 |
| [Narrow the first filters of a photo classifier](convert/narrower-first-layer-filters/README.md) | Replace the first layer of a photo classifier, which uses 3-by-5 filters, with 3-by-3 filters so that the classifier still makes the same predictions. | 4 | 4 | 40 | 33 | 7 | 33 | 5 |
| [Rebuild a photo classifier in an unusual network](convert/photo-classifier-into-unusual-network-pilot/README.md) | Rebuild a small two-class photo classifier in a ten-layer network with unusual units, keeping its predictions, without any example images. | 1 | 0 | 1 | 0 | 1 | 0 | 0 |
| [Turn a photo classifier into an attention network](convert/photo-classifier-to-attention-network/README.md) | Convert a convolutional classifier for 8 cat and dog breeds into a small attention network that makes the same predictions, without any photos. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Turn a photo classifier into a patch-based network](convert/photo-classifier-to-patch-network/README.md) | Convert a convolutional classifier for 8 cat and dog breeds into a network of plain layers applied to image patches, without any photos. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Repack image pixels into channels without changing outputs](convert/pixel-blocks-into-channels/README.md) | Rewrite an image classifier for a layout that stores each 2-by-2 block of pixels as separate channels, keeping its outputs exactly. | 2 | 2 | 10 | 10 | 0 | 10 | 0 |
| [Rebuild a ReLU network with little spare room](convert/relu-network-into-narrow-layers/README.md) | Write the weights of a five-layer network of unusual layer types that matches a given ReLU network, with fewer and fewer spare units. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |
| [Rebuild a ReLU network from unusual layers](convert/relu-network-into-unusual-layers/README.md) | Write the weights of a network made of unusual layer types so that it computes the same function as a given ReLU network. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |
| [Rewrite a graph network for reordered inputs](convert/reordered-graph-network/README.md) | Rewrite every layer of a graph network so that it gives the same output when nodes, input features and hidden units are reordered. | 1 | 1 | 5 | 5 | 0 | 5 | 0 |
| [Rewrite a sine-based graph network for reordered inputs](convert/reordered-graph-network-sine-units/README.md) | Rewrite a graph network with sine and cosine units so that its output is unchanged when its inputs and units are reordered. | 1 | 1 | 5 | 5 | 0 | 5 | 0 |
| [Keep one row of a photo classifier's filters](convert/single-row-first-layer-filters/README.md) | Replace the 3-by-5 first-layer filters of a photo classifier with filters that are only one pixel high, keeping its predictions. | 2 | 1 | 15 | 1 | 14 | 1 | 5 |

## Merge

The solver must combine several networks into one.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Combine a cat-breed and a dog-breed classifier](merge/combine-cat-and-dog-classifiers/README.md) | The solver must merge a classifier of six cat breeds and one of six dog breeds into a single 12-breed classifier of the same size. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Combine two five-breed classifiers](merge/combine-two-five-breed-classifiers/README.md) | The solver must merge two small photo classifiers, each covering five breeds, into one ten-breed classifier of the same size. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Merge two networks by reusing shared units](merge/merge-networks-reusing-shared-units/README.md) | The solver must merge two related networks into one that is too small for both unless units they share are kept only once. | 3 | 3 | 15 | 15 | 0 | 15 | 0 |
| [Switch among several networks with a short code](merge/switch-among-several-networks/README.md) | The solver must merge four or eight small networks into one that copies whichever network a short code in the input selects. | 3 | 3 | 15 | 15 | 0 | 15 | 0 |
| [Switch between two networks with one input bit](merge/switch-between-two-networks/README.md) | The solver must merge two small networks into one that copies either the first or the second, depending on one input bit. | 5 | 5 | 25 | 25 | 0 | 25 | 0 |
| [Merge two classifiers that share an image encoder](merge/two-classifiers-sharing-an-image-encoder/README.md) | Two breed classifiers share an image encoder; the solver must replace their separate final layers by one much narrower set that reproduces both. | 9 | 7 | 90 | 90 | 0 | 70 | 0 |
| [Combine two photo specialists without adding width](merge/two-photo-specialists-same-size/README.md) | The solver must merge two specialist breed classifiers, each derived from one base network, into a single network of the same size. | 4 | 4 | 40 | 22 | 18 | 20 | 18 |
| [Combine two recurrent networks into a smaller one](merge/two-recurrent-networks-into-one/README.md) | The solver must build one small recurrent network that reproduces, at every step, the outputs of two 64-unit recurrent networks reading the same input. | 8 | 7 | 80 | 80 | 0 | 70 | 0 |

## Adapt

The solver must make a network work under new conditions.

| Task | In one sentence | Versions | In the benchmark | Attempts | Passed | Failed | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|---|
| [Adapt a breed classifier to a blurred camera](adapt/breed-classifier-through-blurred-camera/README.md) | Rewrite a 12-breed photo classifier so that it gives the same answers when every photo is strongly blurred. | 1 | 1 | 10 | 8 | 2 | 5 | 0 |
| [Adapt a breed classifier to a changed camera](adapt/breed-classifier-through-new-camera/README.md) | Rewrite a 12-breed photo classifier so that it gives the same answers when photos arrive through a new camera. | 4 | 4 | 40 | 35 | 5 | 35 | 4 |
| [Compensate for missing color samples](adapt/camera-with-missing-color-samples/README.md) | Rewrite a 12-breed photo classifier for a camera that records only some of the color values of each pixel. | 6 | 5 | 60 | 50 | 10 | 49 | 1 |
| [Adapt a classifier to an unknown sensor change](adapt/new-sensor-with-little-evidence/README.md) | Adjust a classifier of sensor readings for a new sensor whose readings are rotated, scaled and shifted by unknown amounts. | 6 | 6 | 64 | 47 | 17 | 47 | 2 |
| [Adapt a person identifier to another wrist device](adapt/person-identifier-on-new-wrist-device/README.md) | Adapt a network that recognises ten people from wrist recordings to a new device, with five labelled examples per person. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
| [Replace decimal weights with small whole numbers](adapt/small-integer-weights/README.md) | Rewrite a small network so that every weight is a small whole number and the outputs stay the same. | 4 | 4 | 20 | 20 | 0 | 20 | 0 |
| [Build a smaller classifier for a different camera](adapt/smaller-classifier-for-new-camera/README.md) | Fill in a smaller network that, from a new camera's images, predicts what an 8-breed classifier says about the original photos. | 1 | 0 | 5 | 0 | 5 | 0 | 0 |
