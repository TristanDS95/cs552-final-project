"""Figures that follow the impact of one SAE feature through GPT-2.

Switching off an SAE feature does not remove anything GPT-2 can see directly.
GPT-2 only sees the feature's impact: its strength (from the SAE encoder) times its
direction (a column of the SAE decoder), a change spread across all 768 numbers of
one hidden state. These figures show that impact with real values:

1. results/impact_where_from.png: where the impact comes from (Berlin, "of", layer 10).
2. results/impact_through_layers.png: how the change moves through layers 11 and 12
   and what it does to P(Germany), next to a neuron edit and a random edit of the same size.
3. results/impact_all_cities.png: all 21 cities at the three spots from causal_tracing.ipynb,
   the top SAE feature against a random direction of the same size and the top neuron.

The setup (prompts, run_gpt2, switching off features and neurons) is the same as in
causal_tracing.ipynb, so the numbers match Parts 2 and 3 of the notebook.
Run from the repo folder after training the SAEs and downloading WikiText-2:

    python build_impact_figures.py

It takes about 20 minutes on a laptop CPU, mostly to switch off every neuron for every city.
"""

import os

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from layer_comparison_SAE import SparseAutoencoder, WikiTextDataset

torch.set_grad_enabled(False)          # we only run the models, never train them

OUT_DIR = 'results'
N_LAYERS = 12
SPOTS = [('last city piece', 2), ('last city piece', 6), ('of', 10)]
EXAMPLE_CITY, EXAMPLE_SPOT, EXAMPLE_LAYER = 'Berlin', 'of', 10
N_RANDOM = 10                          # random directions per city in figure 3
SAE_COLOR, NEURON_COLOR, RANDOM_COLOR = '#2a7ab9', '#a6a6a6', '#444444'

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================================
# 1. GPT-2, the SAEs and the prompts (as in causal_tracing.ipynb)
# ============================================================================

model = GPT2LMHeadModel.from_pretrained('gpt2').eval()
tok = GPT2Tokenizer.from_pretrained('gpt2')

saes = {}
for layer in [2, 6, 10]:
    sae = SparseAutoencoder(d_model=768, d_hidden=2048)
    sae.load_state_dict(torch.load(f'sae_layer{layer}.pt', map_location='cpu'))
    saes[layer] = sae.eval()


def run_gpt2(ids, restore=None):
    """Run GPT-2 on one prompt and save the hidden state after every layer.
    restore=(layer, position, state) pastes a given hidden state in at one spot.
    Returns the next-word probabilities and {layer: (words, 768) hidden states}."""
    states = {}

    def make_hook(layer):
        def hook(_module, _inputs, output):
            is_tuple = isinstance(output, tuple)             # transformers 4 returns a tuple, 5 a tensor
            hidden = output[0] if is_tuple else output
            if restore is not None and restore[0] == layer:
                hidden = hidden.clone()
                hidden[:, restore[1]] = restore[2]
            states[layer] = hidden[0].clone()
            return (hidden,) + tuple(output[1:]) if is_tuple else hidden
        return hook

    hooks = [model.transformer.h[layer - 1].register_forward_hook(make_hook(layer))
             for layer in range(1, N_LAYERS + 1)]
    logits = model(ids).logits
    for h in hooks:
        h.remove()
    return logits[0, -1].softmax(-1), states


CAPITALS = {
    'Berlin': 'Germany', 'Paris': 'France', 'Rome': 'Italy', 'Madrid': 'Spain',
    'Tokyo': 'Japan', 'Moscow': 'Russia', 'Athens': 'Greece', 'Cairo': 'Egypt',
    'Dublin': 'Ireland', 'Oslo': 'Norway', 'Stockholm': 'Sweden', 'Warsaw': 'Poland',
    'Vienna': 'Austria', 'Lisbon': 'Portugal', 'Ottawa': 'Canada', 'Canberra': 'Australia',
    'Beijing': 'China', 'Delhi': 'India', 'Lima': 'Peru', 'Nairobi': 'Kenya',
    'Helsinki': 'Finland', 'Budapest': 'Hungary', 'Bangkok': 'Thailand', 'Havana': 'Cuba',
    'Brussels': 'Belgium', 'Copenhagen': 'Denmark', 'Ankara': 'Turkey', 'Tehran': 'Iran',
    'Baghdad': 'Iraq', 'Kabul': 'Afghanistan', 'Seoul': 'Korea', 'Hanoi': 'Vietnam',
    'Manila': 'Philippines', 'Jakarta': 'Indonesia', 'Santiago': 'Chile', 'Caracas': 'Venezuela',
    'Bogota': 'Colombia', 'Kiev': 'Ukraine', 'Bern': 'Switzerland', 'Amsterdam': 'Netherlands',
}

# Keep the prompts where the country is one token and GPT-2's top answer is correct.
prompts = []
for city, country in CAPITALS.items():
    answer = tok.encode(' ' + country)
    if len(answer) != 1:
        continue
    ids = torch.tensor([[tok.bos_token_id] + tok.encode(f'{city} is the capital of')])
    probs, _ = run_gpt2(ids)
    if tok.decode(int(probs.argmax())).strip() != country:
        continue
    prompts.append(dict(city=city, country=country, ids=ids, answer=answer[0],
                        n_city=len(tok.encode(city))))
print(f'{len(prompts)} prompts: ' + ', '.join(p['city'] for p in prompts))


def position_of(prompt, spot):
    """Where a spot is in the prompt: the last city piece, or "of" (the last word)."""
    return prompt['n_city'] if spot == 'last city piece' else prompt['ids'].shape[1] - 1


# The usual value of each neuron, used to switch neurons off (Part 3 of the notebook).
wiki = WikiTextDataset(tok, max_length=32, data_path='wikitext2_train.txt')
windows = torch.stack([wiki[i] for i in np.linspace(0, len(wiki) - 1, 300).astype(int)])
hidden = model.transformer(windows, output_hidden_states=True).hidden_states
usual = {layer: hidden[layer][:, 1:].reshape(-1, 768).mean(0) for layer in [2, 6, 10]}


def clean_run(prompt, spot, layer):
    """Run the prompt once without edits. Returns the clean hidden state at the spot, and a
    function that gives the share of P(correct country) lost when an edit is applied there."""
    ids, answer = prompt['ids'], prompt['answer']
    clean_probs, clean_states = run_gpt2(ids)
    p_clean = clean_probs[answer].item()
    position = position_of(prompt, spot)
    state = clean_states[layer][position]

    def answer_lost(edit):
        probs, _ = run_gpt2(ids, restore=(layer, position, edit(state)))
        return (p_clean - probs[answer].item()) / p_clean
    return state, answer_lost


def remove_feature(layer, feature):
    """Edit that removes one SAE feature's impact: strength x its decoder direction."""
    def edit(state):
        strength = saes[layer].get_feature_activations(state)[feature]
        return state - strength * saes[layer].decoder.weight[:, feature]
    return edit


def reset_neuron(layer, neuron):
    """Edit that sets one neuron to its usual value."""
    def edit(state):
        state = state.clone()
        state[neuron] = usual[layer][neuron]
        return state
    return edit


def remove_direction(direction):
    """Edit that removes a fixed vector from the hidden state."""
    return lambda state: state - direction


# ============================================================================
# 2. The most important SAE feature and neuron for every city and spot
#    (the one-at-a-time scans from Parts 2 and 3 of the notebook)
# ============================================================================

top = {}      # (spot, layer) -> list of dicts, one per city
for spot, layer in SPOTS:
    rows = []
    for prompt in prompts:
        state, answer_lost = clean_run(prompt, spot, layer)
        strengths = saes[layer].get_feature_activations(state)

        features = strengths.nonzero().flatten().tolist()
        feature_lost = [answer_lost(remove_feature(layer, f)) for f in features]
        neuron_lost = [answer_lost(reset_neuron(layer, n)) for n in range(768)]

        f = features[int(np.argmax(feature_lost))]
        n = int(np.argmax(neuron_lost))
        rows.append(dict(city=prompt['city'],
                         feature=f, feature_size=strengths[f].item(), feature_lost=max(feature_lost),
                         neuron=n, neuron_size=abs(state[n] - usual[layer][n]).item(), neuron_lost=max(neuron_lost)))
    top[(spot, layer)] = rows
    print(f'scanned {spot}, layer {layer}')


# ============================================================================
# 3. Figure 1: where the impact comes from (Berlin, "of", layer 10)
# ============================================================================

berlin = next(p for p in prompts if p['city'] == EXAMPLE_CITY)
example = next(r for r in top[(EXAMPLE_SPOT, EXAMPLE_LAYER)] if r['city'] == EXAMPLE_CITY)
FEATURE, NEURON = example['feature'], example['neuron']

position = position_of(berlin, EXAMPLE_SPOT)
clean_probs, clean_states = run_gpt2(berlin['ids'])
h = clean_states[EXAMPLE_LAYER][position]                 # GPT-2's hidden state: 768 numbers
sae = saes[EXAMPLE_LAYER]
strengths = sae.get_feature_activations(h)                # 2,048 feature strengths, most of them 0
direction = sae.decoder.weight[:, FEATURE]                # the feature's direction: 768 numbers, length 1
impact = strengths[FEATURE] * direction                   # what GPT-2 actually loses
sae_error = h - sae.decoder(strengths)                    # the part of h the SAE does not rebuild

print(f'\n{EXAMPLE_CITY}, "{EXAMPLE_SPOT}", layer {EXAMPLE_LAYER}: feature {FEATURE} (strength {strengths[FEATURE]:.1f}), '
      f'impact length {impact.norm():.1f} of h length {h.norm():.1f}, '
      f'{int((impact.abs() > 0.01).sum())} of 768 numbers change by more than 0.01')

dims = np.arange(768)
active = strengths.nonzero().flatten()
order = active[strengths[active].argsort(descending=True)]

fig, axes = plt.subplots(4, 1, figsize=(10, 9.5), gridspec_kw={'height_ratios': [1, 1, 1, 1.3]})

ax = axes[0]
ax.bar(range(len(order)), strengths[order],
       color=[SAE_COLOR if f == FEATURE else NEURON_COLOR for f in order.tolist()])
i = order.tolist().index(FEATURE)
ax.annotate(f'feature {FEATURE}: {strengths[FEATURE]:.1f}', (i, strengths[FEATURE]),
            xytext=(i + 3, strengths[FEATURE] + 6), arrowprops=dict(arrowstyle='-', color=SAE_COLOR), color=SAE_COLOR)
ax.set_xlim(-1, len(order))
ax.set_xticks([])
ax.set_ylabel('strength')
ax.set_title(f'(a) SAE encoder: the {len(order)} active features (of 2,048), strongest first', loc='left')

ax = axes[1]
ax.vlines(dims, 0, direction, color=SAE_COLOR, linewidth=0.8)
ax.set_ylabel('value')
ax.set_title(f"(b) SAE decoder column {FEATURE}: the feature's direction in GPT-2's 768 numbers (length 1)", loc='left')

ax = axes[2]
ax.vlines(dims, 0, impact, color=SAE_COLOR, linewidth=0.8)
ax.set_ylabel('value')
ax.set_title(f'(c) Impact = {strengths[FEATURE]:.1f} x column {FEATURE}: what is removed from GPT-2 '
             f'(length {impact.norm():.1f})', loc='left')

ax = axes[3]
LIMIT = 15                                                 # a few of GPT-2's numbers are huge; cut them at this value
ax.vlines(dims, 0, h.clamp(-LIMIT, LIMIT), color=NEURON_COLOR, linewidth=0.8,
          label=f'hidden state h at "{EXAMPLE_SPOT}" (length {h.norm():.0f}; includes the SAE error, length {sae_error.norm():.0f})')
ax.vlines(dims, 0, impact, color=SAE_COLOR, linewidth=0.8, label=f'impact of feature {FEATURE} (length {impact.norm():.1f})')
for d in (h.abs() > LIMIT).nonzero().flatten().tolist():
    ax.annotate(f'{h[d]:.0f}', (d, np.sign(h[d].item()) * LIMIT), ha='center', fontsize=8,
                va='bottom' if h[d] > 0 else 'top')
ax.set_ylim(-LIMIT * 1.3, LIMIT * 2)
ax.set_xlabel("GPT-2's 768 numbers")
ax.set_ylabel('value')
ax.legend(loc='upper left', ncol=2, fontsize=8)
ax.set_title(f'(d) GPT-2 continues from h minus the impact (bars past {LIMIT} are cut; values shown)', loc='left')

for ax in axes[1:]:
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_xlim(-5, 772)
fig.suptitle(f'Where the impact of one SAE feature comes from: {EXAMPLE_CITY}, "{EXAMPLE_SPOT}", layer {EXAMPLE_LAYER}')
fig.tight_layout()
fig.savefig(f'{OUT_DIR}/impact_where_from.png', dpi=200)
plt.close(fig)


# ============================================================================
# 4. Figure 2: following each edit through layers 11 and 12 to the answer
# ============================================================================

generator = torch.Generator().manual_seed(0)
random_direction = torch.randn(768, generator=generator)
random_direction = random_direction / random_direction.norm()

edits = [('neuron', f'Neuron {NEURON}\nset to its usual value', NEURON_COLOR, reset_neuron(EXAMPLE_LAYER, NEURON)),
         ('feature', f'SAE feature {FEATURE}\nimpact removed', SAE_COLOR, remove_feature(EXAMPLE_LAYER, FEATURE)),
         ('random', 'Random direction,\nsame size as the impact', RANDOM_COLOR,
          remove_direction(strengths[FEATURE] * random_direction))]

TRACK = [EXAMPLE_LAYER, EXAMPLE_LAYER + 1, EXAMPLE_LAYER + 2]
p_clean = clean_probs[berlin['answer']].item()
change, p_answer = {}, {}
for kind, _, _, edit in edits:
    probs, states = run_gpt2(berlin['ids'], restore=(EXAMPLE_LAYER, position, edit(h)))
    change[kind] = {L: states[L][position] - clean_states[L][position] for L in TRACK}
    p_answer[kind] = probs[berlin['answer']].item()
    first = change[kind][EXAMPLE_LAYER] / change[kind][EXAMPLE_LAYER].norm()
    last = change[kind][TRACK[-1]]
    print(f'{kind:8s} size of the change: ' + ' -> '.join(f'{change[kind][L].norm():.1f}' for L in TRACK)
          + f'   still pointing the same way at layer {TRACK[-1]}: {last @ first / last.norm():.0%}'
          + f'   P({berlin["country"]}) {p_clean:.1%} -> {p_answer[kind]:.1%}')

fig, axes = plt.subplots(3, 4, figsize=(12, 6.5), gridspec_kw={'width_ratios': [1, 1, 1, 0.55]})
for c, L in enumerate(TRACK):
    limit = max(change[kind][L].abs().max().item() for kind, *_ in edits) * 1.05
    for r, (kind, label, color, _) in enumerate(edits):
        ax = axes[r, c]
        ax.vlines(dims, 0, change[kind][L], color=color, linewidth=1.2 if (kind == 'neuron' and L == EXAMPLE_LAYER) else 0.6)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_ylim(-limit, limit)
        ax.set_xlim(-5, 772)
        ax.set_xticks([])
        ax.text(0.02, 0.95, f'size {change[kind][L].norm():.1f}', transform=ax.transAxes, va='top', fontsize=9)
        if r == 0:
            ax.set_title(f'Removed at layer {L}' if L == EXAMPLE_LAYER else f'After layer {L}')
        if c == 0:
            ax.set_ylabel(label, fontsize=9)
for r, (kind, _, color, _) in enumerate(edits):
    ax = axes[r, 3]
    bars = ax.barh([1, 0], [p_clean, p_answer[kind]], color=['white', color], edgecolor=['#808080', color])
    ax.bar_label(bars, [f'{p_clean:.0%}', f'{p_answer[kind]:.0%}'], fontsize=9, padding=2)
    ax.set_yticks([1, 0], ['clean', 'edited'], fontsize=9)
    ax.set_xlim(0, 0.75)
    ax.set_xticks([])
    for side in ('top', 'right', 'bottom'):
        ax.spines[side].set_visible(False)
    if r == 0:
        ax.set_title(f'P({berlin["country"]})')
fig.suptitle(f'Following each edit through GPT-2: change in all 768 numbers at "{EXAMPLE_SPOT}" '
             f'(same scale within a column)')
fig.tight_layout()
fig.savefig(f'{OUT_DIR}/impact_through_layers.png', dpi=200)
plt.close(fig)


# ============================================================================
# 5. Figure 3: all 21 cities, top SAE feature vs a random direction of the same size
# ============================================================================

generator = torch.Generator().manual_seed(1)
random_directions = torch.randn(N_RANDOM, 768, generator=generator)
random_directions = random_directions / random_directions.norm(dim=1, keepdim=True)

print()
for spot, layer in SPOTS:
    for prompt, row in zip(prompts, top[(spot, layer)]):
        _, answer_lost = clean_run(prompt, spot, layer)
        row['random_lost'] = np.mean([answer_lost(remove_direction(row['feature_size'] * d))
                                      for d in random_directions])
    rows = top[(spot, layer)]
    print(f'{spot:16s} layer {layer:2d}: answer lost, average over cities: '
          f'top SAE feature {np.mean([r["feature_lost"] for r in rows]):.1%}, '
          f'random direction of the same size {np.mean([r["random_lost"] for r in rows]):.1%}, '
          f'top neuron {np.mean([r["neuron_lost"] for r in rows]):.1%}')

fig, axes = plt.subplots(1, len(SPOTS), figsize=(12, 4.3), sharey=True)
for ax, (spot, layer) in zip(axes, SPOTS):
    rows = top[(spot, layer)]
    for r in rows:   # a thin line joins each city's feature to its random directions
        ax.plot([r['feature_size']] * 2, [r['random_lost'], r['feature_lost']], color='#d0d0d0', linewidth=0.8, zorder=1)
    ax.scatter([r['feature_size'] for r in rows], [r['feature_lost'] for r in rows], color=SAE_COLOR, s=22,
               label='top SAE feature (impact removed)', zorder=3)
    ax.scatter([r['feature_size'] for r in rows], [r['random_lost'] for r in rows], color=RANDOM_COLOR, marker='x',
               s=22, label=f'random direction, same size (average of {N_RANDOM})', zorder=3)
    ax.scatter([r['neuron_size'] for r in rows], [r['neuron_lost'] for r in rows], color=NEURON_COLOR, marker='s',
               s=18, label='top neuron (set to its usual value)', zorder=2)
    ax.axhline(0, color='black', linewidth=0.5)
    name = 'Last city piece' if spot == 'last city piece' else '"of"'
    ax.set_title(f'{name}, layer {layer}')
    ax.set_xlabel('size of the edit to the hidden state')
axes[0].set_ylabel('answer lost')
axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9, frameon=False)
fig.suptitle(f"All {len(prompts)} cities: removing an SAE feature's impact versus a random direction "
             f'of the same size and the top neuron')
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f'{OUT_DIR}/impact_all_cities.png', dpi=200)
plt.close(fig)

print(f'\nSaved {OUT_DIR}/impact_where_from.png, {OUT_DIR}/impact_through_layers.png and {OUT_DIR}/impact_all_cities.png')
