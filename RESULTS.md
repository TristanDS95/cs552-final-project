# Results

## 1. Sparse autoencoders on GPT-2 Small

Each SAE maps a 768-number hidden state to 2,048 features and back, with an L1 penalty (weight lambda) that keeps most features off.
It was trained for 10 epochs on about 2.26M tokens of WikiText-2.

### How well each SAE works

| | Layer 2 | Layer 6 | Layer 10 |
|---|---|---|---|
| lambda (sparsity penalty) | 0.0025 | 0.005 | 0.009 |
| Variance of the hidden states explained | 0.867 | 0.771 | 0.756 |
| Active features per token (of 2,048) | 47.5 (2.3%) | 53.6 (2.6%) | 64.5 (3.2%) |

Deeper layers are harder to reconstruct.
Lambda was raised with depth because the hidden states grow larger in later layers.

![Layer metrics](results/fig_layer_metrics.png)

### SAE features versus raw neurons

For each of four topics (geography, science, people, sports), we picked the two SAE features and the two raw neurons that fire most strongly on that topic's test sentences.
We then counted by hand how many of each unit's 10 strongest examples in WikiText-2 fit the topic.

| Average on-topic examples (of 10) | Layer 2 | Layer 6 | Layer 10 |
|---|---|---|---|
| Top-2 SAE features | 8.6 | 10.0 | 10.0 |
| Top-2 raw neurons | 3.9 | 4.5 | 3.0 |

Examples of layer 6 SAE features:

| Feature | Fires on |
|---|---|
| 757 | country names (Germany, China, Japan) |
| 93 | seas and large regions (Pacific, Gulf, Sinai) |
| 1320 | chemicals (chlorine, cadmium, sulfide) |
| 1104 | molecular biology (proteins, receptors, neurons) |
| 29 | famous surnames (Churchill, Messi, Federer) |
| 381 | scoring (goal, goals, scored) |

Most raw neurons mix unrelated tokens.
For example, raw neuron 67 fires on some country names but also on the "C" in "degrees C".

### What the features fire on changes with depth

- **Layer 2:** several features track one word ("coast", "water", "his").
- **Layer 6:** features fire on the topical word itself, such as a country or a chemical.
- **Layer 10:** half the features fire on the words around an entity instead, such as "of" in "the coast of".

We treat this as a hypothesis: it rests on one SAE per layer and on how the top features were picked.

![Layer categories](results/fig_layer_categories.png)

## 2. Causal tracing

We give GPT-2 the prompt "*City* is the capital of" and add noise to the city's input, so the model no longer knows which city it is.
We then paste back one hidden state from the normal run, for one word at one layer, and measure how much of the correct country's probability comes back.
21 of 40 capitals were kept: the ones where GPT-2's top answer is the correct country.

### One prompt: "Berlin is the capital of"

| Run | P(Germany) |
|---|---|
| Normal | 0.52 |
| Noise on "Berlin" | 0.004 |
| Noise, then "lin" pasted back at layer 2 | 0.21 |

![Berlin trace](results/berlin_trace.png)

### Average over 21 prompts

Score: share of the lost probability that comes back (0 = none, 1 = all).

![Average trace](results/average_trace.png)

- **Last piece of the city name, layers 1-8:** about 0.4 at layers 1-2, fading to 0 by layer 12.
  GPT-2 works out which city it read here.
- **The last word, "of", layers 9-12:** rises from layer 9 to 1.0 at layer 12.
  The answer has moved here, ready to be said.
- **"is", "the", "capital":** near 0.
- **Earlier city pieces** (such as "Ber" in "Berlin"): 0.05, since the first piece alone does not identify the city.

The fact is handed from the city to "of" around layers 9-11.
Two squares score high by construction and are not findings: "of" at layer 12 is GPT-2's final state for the answer, and the city piece at layer 1 directly undoes the noise.

## 3. Switching off SAE features

At the three spots where causal tracing found the fact and we have an SAE (the last city piece at layers 2 and 6, and "of" at layer 10), we switched off one SAE feature at a time and measured the share of the correct country's probability lost.
Switching off a feature subtracts its strength times its direction from the hidden state and leaves everything else as it was.

### One prompt: "Berlin is the capital of"

We switched off each active feature on its own and ranked the features by answer lost.
The table compares the top feature by answer lost with the strongest feature (highest activation).

| Spot | Top feature by answer lost | Answer lost | Its strength rank | Strongest feature | Its answer lost |
|---|---|---|---|---|---|
| City piece, layer 2 | 955 | 15% | 1 of 120 | 955 | 15% |
| City piece, layer 6 | 1170 | 33% | 2 of 110 | 1146 | 11% |
| "of", layer 10 | 340 | 36% | 4 of 52 | 190 | 22% |

The features GPT-2 uses are among the strong ones, but the strongest feature is not always the one it uses most.

### All 21 prompts

![SAE ablation](results/sae_ablation.png)

- **Only a few features matter.** Per city, 4 to 7 features cost more than 5% of the answer, out of 59 to 138 active.
- **City name (layers 2 and 6): features for single cities.** Feature 338 costs 93% of Paris's answer, 386 costs 78% of Caracas's and 678 costs 59% of Hanoi's. Each matters for one city only.
- **"of" (layer 10): features shared by every city.** Features 340 and 1496 cost 32% and 23% on average, across nearly all cities. Feature 1037 matters only for the three Nordic capitals.
- **The report's geography features:** 757 and 10 are among the least important at the city name (switching them off slightly helps), while 1496 ranks second of 178 at "of".

## 4. SAE features versus raw neurons

At the same three spots, we also switched off raw neurons, setting each to its average value over WikiText-2 (setting them to 0 would break GPT-2, since a few neurons are large on every word).
For each city we switched off its 1, 3 and 10 most important units together and measured the share of the answer lost.

![SAE versus neurons](results/sae_vs_neurons.png)

| Spot | 1 SAE feature | 1 neuron | 3 SAE features | 3 neurons | 10 SAE features | 10 neurons |
|---|---|---|---|---|---|---|
| City piece, layer 2 | 26% | 11% | 42% | 25% | 62% | 51% |
| City piece, layer 6 | 23% | 16% | 37% | 27% | 56% | 49% |
| "of", layer 10 | 37% | 15% | 73% | 33% | 91% | 66% |

- A few SAE features carry more of the fact than the same number of neurons at every spot. The best single SAE feature beats the best single neuron in 17, 16 and 20 of 21 cities.
- The gap is largest at "of" (layer 10), where the SAE is ahead in all 21 cities for 3 and 10 units.
- The gap shrinks as more units are switched off, so the SAE's advantage is concentration: the fact sits in fewer units.

This gives cause-and-effect support to the claim in section 1, which rested on what units fire on.

## 5. Following a feature's impact

Switching off an SAE feature does not remove anything GPT-2 sees directly.
GPT-2 only sees the feature's impact: its strength (from the SAE encoder) times its direction (a column of the SAE decoder), a change spread across all 768 numbers of one hidden state.
`build_impact_figures.py` shows this impact with real values.

### Where the impact comes from

For Berlin at "of", layer 10, the most important feature is 340, with strength 15.7.
Its impact has length 15.7, about 11% of the hidden state's length (147), and changes 760 of its 768 numbers.
The part of the hidden state the SAE does not rebuild (length 55) stays in.

![Where the impact comes from](results/impact_where_from.png)

### Following each edit through layers 11 and 12

| Edit at "of", layer 10 | Size of the change: layer 10, 11, 12 | P(Germany) |
|---|---|---|
| Neuron 393 set to its usual value | 7.2, 12.1, 15.0 | 52% to 45% |
| Impact of SAE feature 340 removed | 15.7, 21.2, 28.3 | 52% to 33% |
| Random direction of the same size removed | 15.7, 18.4, 19.6 | 52% to 48% |

GPT-2's last two layers enlarge and reshape the change from removing feature 340, while a random change of the same size mostly passes through.
This is one example.

![Impact through layers](results/impact_through_layers.png)

### All 21 cities

For each city and spot, we compared the top SAE feature with a random direction of the same size (average of 10) and with the top neuron.

| Spot | Top SAE feature | Random direction, same size | Top neuron |
|---|---|---|---|
| City piece, layer 2 | 26% | 3% | 11% |
| City piece, layer 6 | 23% | 3% | 16% |
| "of", layer 10 | 37% | 2% | 15% |

- A random change as large as a feature's impact removes almost none of the answer, so the effect comes from the feature's direction, not from the size of the edit.
- Neuron edits are usually smaller than feature edits (most clearly at "of"), yet they remove more of the answer than random changes of a larger size.

![All cities](results/impact_all_cities.png)

## Limitations

- The on-topic counts are made by hand, and some are judgment calls.
- The topic results in section 1 are correlational: they show what features fire on, not whether GPT-2 uses them.
- SAE features and neurons make different edits (a direction versus a single number), so section 4 compares each method's own units, not edits of equal size.
- Switching off a feature at one spot can miss information GPT-2 also gets from other words, and "answer lost" does not separate "which country" from "a place name comes next".
- The test sentences are not perfectly balanced across topics ("coast", "water" and "his" recur within single topics), which may explain some layer 2 features.
- Causal tracing used one prompt wording and 21 prompts, and repairs whole hidden states, without separating the attention and MLP parts.
