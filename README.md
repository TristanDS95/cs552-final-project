# How does GPT-2 store knowledge? Sparse autoencoders and causal tracing

Final project for CS/DS 552 (Generative AI), by Ivan Daunis, Sakshi Nikam and Tristan Sahagian.

Single neurons in a language model often respond to several unrelated concepts, which makes them hard to read.
We train sparse autoencoders (SAEs) on the hidden states of GPT-2 Small at layers 2, 6 and 10, and compare what their features reveal with what the raw neurons reveal.
We then use causal tracing to find which hidden states GPT-2 actually uses to recall a fact ("Berlin is the capital of" -> "Germany").

See [RESULTS.md](RESULTS.md) for the findings.

## Files

| File | What it does |
|---|---|
| `download_wiki.py` | Downloads the WikiText-2 training text to `wikitext2_train.txt` |
| `layer_comparison_SAE.py` | Trains an SAE on one GPT-2 layer and prints its top features, raw-neuron comparisons and category-selective units |
| `test_sentences.py` | The 80 test sentences (20 each for geography, science, people and sports) used to find category-selective units |
| `build_layer_comparison.py` | Builds the layer comparison figures from the numbers recorded in the training logs |
| `causal_tracing.ipynb` | Causal tracing on GPT-2 Small, explained step by step |
| `results/` | Key figures |
| `report/` | The final report (`finalproject.tex`) and the figures it uses; upload the folder to Overleaf to compile it |

Model weights (`sae_layer*.pt`) and the WikiText-2 data are not included.
They are recreated by the steps below.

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

2. Train an SAE and analyze it, once per layer.
   Each run saves `sae_layer<N>.pt` and writes its full log to `runs/layer_<NN>/results.txt`.
   If the `.pt` file already exists, training is skipped and the saved SAE is analyzed.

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
   It needs only GPT-2, not the SAEs, and takes about a minute on a laptop CPU.

Tested with torch 2.11, transformers 4.57, numpy 2.1 and matplotlib 3.10.
