# How does GPT-2 store knowledge? Sparse autoencoders and causal tracing

Final project for CS/DS 552 (Generative AI), by Ivan Daunis, Sakshi Nikam and Tristan Sahagian.

**Goal:** find how GPT-2 Small stores facts.
Single neurons mix unrelated concepts, so we train sparse autoencoders (SAEs) to split hidden states into cleaner features and compare them with raw neurons.

## Steps

1. **SAE at layer 6.** Trained on WikiText-2, after fixing early problems such as the first token dominating every feature.
   Topic features (countries, chemicals, surnames) were much cleaner than raw neurons.
2. **Topic test sentences.** Our first sentences picked up grammar instead of topic, so we rewrote them as 20 grammar-balanced sentences per topic.
3. **Layers 2, 6 and 10.** SAE features beat raw neurons at every layer, and what they fire on seemed to shift with depth.
4. **Causal tracing.** Scrambling the city in "*City* is the capital of" shows GPT-2 holds the fact on the city name until about layer 8, then moves it to "of".
5. **Switching off SAE features.** At those spots, only a few features matter: single-city features at the city name, and features shared by every city at "of".
6. **SAE features versus raw neurons.** Switching off the few most important SAE features removes more of the answer than the same number of neurons, at every spot.
7. **Following a feature's impact.** Switching off a feature removes its impact (strength times decoder direction) from all 768 numbers of GPT-2's hidden state.
   A random change of the same size barely affects the answer, so the effect comes from the direction, not the size.

See [RESULTS.md](RESULTS.md) for details.

## Files

| File | What it does |
|---|---|
| `download_wiki.py` | Downloads the WikiText-2 training text to `wikitext2_train.txt` |
| `layer_comparison_SAE.py` | Trains an SAE on one GPT-2 layer and prints its top features, raw-neuron comparisons and category-selective units |
| `test_sentences.py` | The 80 test sentences (20 each for geography, science, people and sports) used to find category-selective units |
| `build_layer_comparison.py` | Builds the layer comparison figures from the numbers recorded in the training logs |
| `causal_tracing.ipynb` | Causal tracing on GPT-2 Small, then which SAE features GPT-2 uses at the traced spots and how they compare with raw neurons, explained step by step |
| `build_impact_figures.py` | Figures that follow one SAE feature's impact through GPT-2, with a random-direction control across all cities |
| `sae_layer2.pt`, `sae_layer6.pt`, `sae_layer10.pt` | The trained SAEs used for every result in this repo (about 13 MB each) |
| `results/` | Key figures |
| `report/` | The final report (`finalproject.tex`) and the figures it uses; upload the folder to Overleaf to compile it |

The WikiText-2 training text is not included; step 1 below downloads it.

## Setup

Use Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

GPT-2 Small (about 500 MB) downloads automatically the first time it is used.

## How to run

Run every command from this folder.

1. Download the training text:

   ```bash
   python download_wiki.py
   ```

2. Analyze each SAE, once per layer.
   Each run writes its full log to `runs/layer_<NN>/results.txt`.
   The trained SAEs are included, so training is skipped and the saved SAE is analyzed.
   To retrain one from scratch, delete its `sae_layer<N>.pt` first; the new SAE will differ slightly from ours.

   ```bash
   python layer_comparison_SAE.py --layer 2 --lam 0.0025
   python layer_comparison_SAE.py --layer 6 --lam 0.005
   python layer_comparison_SAE.py --layer 10 --lam 0.009
   ```

   A GPU is used if available (CUDA, or MPS on a Mac).

3. Rebuild the layer comparison figures in `results/`:

   ```bash
   python build_layer_comparison.py
   ```

4. Open `causal_tracing.ipynb` and run all cells.
   Part 1 (causal tracing) needs only GPT-2. Parts 2 and 3 need the included SAEs and `wikitext2_train.txt` from step 1.
   The whole notebook takes about 15 minutes on a laptop CPU.

5. Build the figures that follow one feature's impact through GPT-2 (about 20 minutes on a laptop CPU):

   ```bash
   python build_impact_figures.py
   ```

   It saves `impact_where_from.png`, `impact_through_layers.png` and `impact_all_cities.png` in `results/`.

Tested with two setups, which give the same results:

- torch 2.11, transformers 4.57, numpy 2.1 and matplotlib 3.10
- torch 2.15, transformers 5.27, numpy 2.5 and matplotlib 3.11 (a fresh `pip install -r requirements.txt`)
