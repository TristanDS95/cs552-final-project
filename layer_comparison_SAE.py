# ============================================================================
# Sparse Autoencoder for Transformer Interpretability
# Project: CS/DS 552 - Generative AI
# Authors: Ivan Daunis, Sakshi Nikam, Tristan Sahagian
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Model, GPT2Tokenizer, AutoModel, AutoTokenizer
from typing import Dict, List, Tuple
from tqdm import tqdm
import os
import re
from test_sentences import CATEGORIES   # grammar-balanced, 20 per category

# ============================================================================
# 1. DATA LOADING & PREPROCESSING
# ============================================================================

class WikiTextDataset(Dataset):
    """Simple dataset wrapper for WikiText-2 or similar text data"""

    def __init__(self,
                 tokenizer: AutoTokenizer,
                 max_length: int = 128,
                 data_path: str = None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        if data_path:
            with open(data_path, 'r', encoding='utf-8') as f:
                text = f.read()
            # Undo WikiText's tokenization artifacts so GPT-2 sees natural text
            text = text.replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.')
            text = re.sub(r'^\s*=.*=\s*$', '', text, flags=re.M)   # drop "= = Heading = =" lines
            text = re.sub(r' ([.,;:!?)\]\'’])', r'\1', text)        # "word ," -> "word,"
            text = re.sub(r'([(\[]) ', r'\1', text)                 # "( word" -> "(word"
            text = re.sub(r'\n\s*\n+', '\n', text)                  # collapse blank lines
        else:
            # Use sample WikiText-2 style data
            sample_texts = [
                "The capital of France is Paris and it is known for the Eiffel Tower.",
                "Quantum mechanics is a fundamental theory in physics that describes nature at the smallest scales.",
                "The Great Wall of China is a series of fortifications built across the historical northern borders of China.",
                "Photosynthesis is the process by which green plants use sunlight to synthesize foods.",
                "The Amazon Rainforest is the largest rainforest in the world, covering much of northwestern Brazil.",
                "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
                "The human brain contains approximately 86 billion neurons.",
                "DNA stands for deoxyribonucleic acid and carries genetic instructions.",
                "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions.",
                "Albert Einstein developed the theory of relativity in the early 20th century."
            ]
            text = " ".join(sample_texts)

        # Tokenize the whole text (no truncation), then cut it into equal-length,
        # half-overlapping windows so every example has the same length and the
        # DataLoader can stack them into a batch.
        tokens = tokenizer.encode(text)
        self.data = [tokens[i:i + max_length]
                     for i in range(0, len(tokens) - max_length + 1, max_length // 2)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.long)


# ============================================================================
# 2. SPARSE AUTOENCODER ARCHITECTURE
# ============================================================================

class SparseAutoencoder(nn.Module):
    """
    Sparse Autoencoder for decomposing transformer hidden states into
    interpretable, disentangled features.

    Based on Anthropic's work on sparse autoencoders for interpretability.
    """

    def __init__(self,
                 d_model: int,           # Input dimension (768 for GPT-2 Small, 512 for Pythia-70M)
                 d_hidden: int = 2048,   # Hidden dimension (typically 4-8x d_model)
                 sparsity_penalty: float = 0.001,  # L1 regularization strength
                 activation: str = 'relu'
                 ):
        super().__init__()

        self.d_model = d_model
        self.d_hidden = d_hidden
        self.sparsity_penalty = sparsity_penalty

        # Encoder: Hidden State -> Latent Features
        self.encoder = nn.Linear(d_model, d_hidden)

        # Decoder: Latent Features -> Reconstructed Hidden State
        self.decoder = nn.Linear(d_hidden, d_model)

        # Activation function
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        else:
            self.act = nn.ReLU()

        # Initialize weights (important for sparse autoencoders)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights for better sparse feature learning"""
        # Xavier initialization for encoder
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)

        # Orthogonal initialization for decoder (helps with disentanglement)
        nn.init.orthogonal_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through sparse autoencoder

        Args:
            x: Input hidden states of shape (batch_size, d_model)

        Returns:
            latent: Sparse latent features (batch_size, d_hidden)
            reconstruction: Reconstructed hidden states (batch_size, d_model)
            sparsity_loss: L1 sparsity penalty
        """
        # Encode
        latent = self.encoder(x)
        latent = self.act(latent)

        # Decode
        reconstruction = self.decoder(latent)

        # Sparsity penalty (L1 on latent activations): sum over features, mean over
        # tokens. Averaging over features too would shrink the penalty ~d_hidden times.
        sparsity_loss = self.sparsity_penalty * latent.abs().sum(dim=-1).mean()

        return latent, reconstruction, sparsity_loss

    def get_feature_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Get just the latent feature activations (for analysis)"""
        latent = self.encoder(x)
        return self.act(latent)


# ============================================================================
# 3. TRANSFORMER ACTIVATION EXTRACTOR
# ============================================================================

class TransformerActivationExtractor:
    """
    Extract hidden layer activations from a pretrained transformer model.
    """

    def __init__(self,
                 model_name: str = 'gpt2',
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 layer: int = -1):
        self.device = device
        self.model_name = model_name
        self.layer = layer  # which hidden_states entry feeds the SAE (0 = embeddings)

        # Load model and tokenizer
        if 'gpt2' in model_name.lower():
            self.model = GPT2Model.from_pretrained(model_name)
            self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        else:
            self.model = AutoModel.from_pretrained(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = self.model.to(device)
        self.model.eval()
        self.d_model = self.model.config.hidden_size

    def extract_activations(self,
                            input_ids: torch.Tensor,
                            layer_idx: int = None) -> Dict[str, torch.Tensor]:
        """
        Extract hidden state activations for given input tokens.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            layer_idx: Specific layer to extract (None for all layers)

        Returns:
            Dictionary mapping 'layer_i' to hidden states (batch, seq_len, d_model).
            layer_0 is the embedding output; layer_i is the output of block i.
        """
        with torch.no_grad():
            outputs = self.model(input_ids, output_hidden_states=True)

        return {f'layer_{i}': h for i, h in enumerate(outputs.hidden_states)
                if layer_idx is None or i == layer_idx}

    def get_residual_stream(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Get the residual stream at self.layer from the transformer.
        This is what we'll feed into the sparse autoencoder.

        Returns:
            Hidden states of shape (batch_size, seq_len, d_model)
        """
        with torch.no_grad():
            outputs = self.model(input_ids, output_hidden_states=True)
        return outputs.hidden_states[self.layer]


# ============================================================================
# 4. TRAINING PIPELINE
# ============================================================================

class SparseAutoencoderTrainer:
    """
    Training pipeline for the sparse autoencoder.
    """

    def __init__(self,
                 sae: SparseAutoencoder,
                 extractor: TransformerActivationExtractor,
                 dataset: WikiTextDataset,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 lr: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 50,
                 sparsity_lambda: float = 0.001):

        self.sae = sae.to(device)
        self.extractor = extractor
        self.dataset = dataset
        self.device = device
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
        # Halve the learning rate 3 times over training, whatever the epoch count
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=max(1, epochs // 3), gamma=0.5)

        self.epochs = epochs
        self.sparsity_lambda = sparsity_lambda

        # Training history
        self.history = {
            'reconstruction_loss': [],
            'sparsity_loss': [],
            'total_loss': [],
            'sparsity_ratio': []
        }

    def train(self, verbose: bool = True):
        """
        Train the sparse autoencoder on transformer activations.
        """
        self.sae.train()

        for epoch in range(self.epochs):
            epoch_losses = []
            epoch_recon_losses = []
            epoch_sparsity_losses = []
            epoch_sparsity_ratios = []

            for batch_idx, batch in enumerate(tqdm(self.dataloader, desc=f'Epoch {epoch}')):
                batch = batch.to(self.device)

                # Get transformer hidden states
                # hidden_states = self.extractor.get_residual_stream(batch)
                hidden_states = self.extractor.get_residual_stream(batch)[:, 1:, :]   # drop first token

                # Flatten for SAE input: (batch, seq_len, d_model) -> (batch*seq_len, d_model)
                batch_size, seq_len, d_model = hidden_states.shape
                hidden_flat = hidden_states.reshape(-1, d_model)

                # Forward pass through SAE
                latent, reconstruction, sparsity_loss = self.sae(hidden_flat)

                # Reconstruction loss (MSE)
                reconstruction_loss = F.mse_loss(reconstruction, hidden_flat)

                # Total loss
                total_loss = reconstruction_loss + sparsity_loss

                # Backward pass
                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()

                # Keep each feature's decoder direction at unit norm so the L1
                # penalty can't be dodged by shrinking latents / growing weights
                with torch.no_grad():
                    self.sae.decoder.weight /= self.sae.decoder.weight.norm(dim=0, keepdim=True)

                # Track metrics
                epoch_losses.append(total_loss.item())
                epoch_recon_losses.append(reconstruction_loss.item())
                epoch_sparsity_losses.append(sparsity_loss.item())

                # Sparsity ratio: average fraction of features active (> 0) per token.
                # Lower = sparser.
                with torch.no_grad():
                    sparsity_ratio = (latent > 0).float().mean().item()
                    epoch_sparsity_ratios.append(sparsity_ratio)

            # Update scheduler
            self.scheduler.step()

            # Log epoch metrics
            avg_loss = np.mean(epoch_losses)
            avg_sparsity = np.mean(epoch_sparsity_ratios)

            if verbose:
                print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Active features/token={avg_sparsity:.2%}")

            self.history['reconstruction_loss'].append(np.mean(epoch_recon_losses))
            self.history['sparsity_loss'].append(np.mean(epoch_sparsity_losses))
            self.history['total_loss'].append(avg_loss)
            self.history['sparsity_ratio'].append(avg_sparsity)

        return self.history

    def get_feature_importance(self,
                               input_ids: torch.Tensor,
                               top_k: int = 20) -> Dict[str, List[Tuple[int, float]]]:
        """
        Analyze which features are most important for different input categories.

        Returns:
            Dictionary mapping feature indices to (feature_id, importance_score)
        """
        self.sae.eval()

        with torch.no_grad():
            # hidden_states = self.extractor.get_residual_stream(input_ids)
            hidden_states = self.extractor.get_residual_stream(input_ids)[:, 1:, :]   # drop first token

            batch_size, seq_len, d_model = hidden_states.shape
            hidden_flat = hidden_states.reshape(-1, d_model)

            # Get latent activations
            latent = self.sae.get_feature_activations(hidden_flat)

            # Calculate feature importance (mean activation across all positions)
            feature_importance = torch.mean(torch.abs(latent), dim=0)

            # Get top-k features
            top_k_indices = torch.topk(feature_importance, top_k)

            feature_importance_dict = {
                'feature_id': top_k_indices.indices.tolist(),
                'importance': top_k_indices.values.tolist()
            }

        return feature_importance_dict


# ============================================================================
# 5. VISUALIZATION & ANALYSIS
# ============================================================================

class FeatureVisualizer:
    """
    Visualization tools for analyzing sparse autoencoder features.
    """

    @staticmethod
    def plot_training_history(history: Dict[str, List[float]],
                              save_path: str = None):
        """Plot training loss curves"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].plot(history['reconstruction_loss'], label='Reconstruction Loss')
        axes[0, 0].set_title('Reconstruction Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()

        axes[0, 1].plot(history['sparsity_ratio'], label='Sparsity Ratio', color='green')
        axes[0, 1].set_title('Sparsity Ratio')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Ratio')
        axes[0, 1].legend()

        axes[1, 0].plot(history['total_loss'], label='Total Loss', color='purple')
        axes[1, 0].set_title('Total Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()

        axes[1, 1].plot(history['reconstruction_loss'], label='Reconstruction')
        axes[1, 1].plot(history['sparsity_loss'], label='Sparsity Penalty')
        axes[1, 1].set_title('Loss Components')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.close(fig)

    @staticmethod
    def plot_feature_activations(latent: torch.Tensor,
                                 feature_ids: List[int] = None,
                                 save_path: str = None):
        """
        Plot activation heatmap for latent features.

        Args:
            latent: Latent activations of shape (batch*seq_len, d_hidden)
            feature_ids: Specific features to visualize (None for all)
        """
        if feature_ids is None:
            feature_ids = list(range(latent.shape[1]))

        # Select features
        if len(feature_ids) > 20:
            feature_ids = feature_ids[:20]  # Limit for readability

        feature_activations = latent[:, feature_ids]

        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(feature_activations.cpu().numpy().T,
                       aspect='auto',
                       cmap='viridis',
                       interpolation='nearest')

        ax.set_xlabel('Position (flattened batch × seq_len)')
        ax.set_ylabel('Feature ID')
        ax.set_title('Feature Activation Heatmap')

        plt.colorbar(im, ax=ax, label='Activation Strength')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.close(fig)

    @staticmethod
    def compare_raw_vs_sae(raw_activations: torch.Tensor,
                           sae_latent: torch.Tensor,
                           feature_ids: List[int] = None,
                           save_path: str = None):
        """
        Compare raw transformer activations vs. SAE features.

        This addresses the professor's question about what the SAE gains.
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))

        # Raw activations: the 20 most active neurons (fair comparison with the
        # top SAE features below, rather than an arbitrary first 20)
        top_raw = torch.topk(raw_activations.abs().mean(dim=0),
                             min(20, raw_activations.shape[1])).indices
        raw_features = raw_activations[:, top_raw]
        im1 = axes[0].imshow(raw_features.cpu().numpy().T, aspect='auto', cmap='viridis')
        axes[0].set_title('Raw Transformer Hidden States (Top 20 most active neurons)')
        axes[0].set_xlabel('Position')
        axes[0].set_ylabel('Feature Dimension')
        plt.colorbar(im1, ax=axes[0])

        # SAE latent features
        if feature_ids is None:
            feature_ids = list(range(sae_latent.shape[1]))

        sae_features = sae_latent[:, feature_ids]
        im2 = axes[1].imshow(sae_features.cpu().numpy().T, aspect='auto', cmap='viridis')
        axes[1].set_title(f'Sparse Autoencoder Features (Top {len(feature_ids)})')
        axes[1].set_xlabel('Position')
        axes[1].set_ylabel('Feature ID')
        plt.colorbar(im2, ax=axes[1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.close(fig)


_hidden_cache = {}  # (layer, window index) -> hidden states, so repeated calls don't re-run GPT-2


def top_activating_examples(extractor, dataset, unit, sae=None, k=10, n_windows=1000, ctx=12, sign=1):
    """Print the k tokens where an SAE feature (sae given) or raw neuron (sae=None) fires hardest.
    Windows are spread across the whole corpus; sign=-1 shows a raw neuron's most negative tokens."""
    tok = extractor.tokenizer
    step = max(2, len(dataset) // n_windows)          # step >= 2 also avoids overlapping windows
    acts, where = [], []
    for w in range(0, len(dataset), step):
        key = (extractor.layer, w)
        if key not in _hidden_cache:
            ids = dataset[w].unsqueeze(0).to(extractor.device)
            _hidden_cache[key] = extractor.get_residual_stream(ids)[0, 1:]
        h = _hidden_cache[key]
        with torch.no_grad():
            a = sae.get_feature_activations(h)[:, unit] if sae is not None else sign * h[:, unit]
        acts.append(a.cpu())
        where += [(w, p + 1) for p in range(len(a))]
    acts = torch.cat(acts)
    for i in torch.topk(acts, k).indices.tolist():
        w, p = where[i]
        ids = dataset[w].tolist()
        before = tok.decode(ids[max(0, p - ctx):p]).replace('\n', ' ')
        token = tok.decode([ids[p]]).replace('\n', '\\n')
        print(f"{sign * acts[i]:7.2f} | ...{before}<<{token}>>")
        # print(f"{sign * acts[i]:7.2f} | ...{tok.decode(ids[max(0, p - ctx):p])}[[{tok.decode([ids[p]])}]]")


def category_features(extractor, categories, sae=None, top_n=5):
    """categories: {name: [sentences]}. Prints the SAE features (sae given) or raw neurons
    (sae=None) that fire much more on one category than on the others.
    Returns {category: [unit ids]}."""
    means = {}
    for name, sents in categories.items():
        acts = []
        for s in sents:
            ids = torch.tensor([extractor.tokenizer.encode(s)]).to(extractor.device)
            h = extractor.get_residual_stream(ids)[0, 1:]
            with torch.no_grad():
                a = sae.get_feature_activations(h) if sae is not None else h
            acts.append(a.max(0).values)   # strongest token in the sentence
        means[name] = torch.stack(acts).mean(0)
    found = {}
    for name in categories:
        others = torch.stack([means[o] for o in categories if o != name]).mean(0)
        top = torch.topk(means[name] - others, top_n)
        found[name] = top.indices.tolist()
        print(f"{name:12s}", [(i, round(v, 2)) for i, v in zip(top.indices.tolist(), top.values.tolist())])
    return found

# helper function to create output directories for each layer
def run_dir(layer: int) -> str:
    """Output folder for one layer, e.g. runs/layer_02. Created if missing."""
    path = os.path.join('runs', f'layer_{layer:02d}')
    os.makedirs(path, exist_ok=True)
    return path

# ============================================================================
# 6. MAIN EXECUTION SCRIPT
# ============================================================================

def main(layer: int = 6, sparsity_penalty: float = 0.005, epochs: int = 10):
    """
    Main execution script for the project.
    """
    # Configuration
    config = {
        'model_name': 'gpt2',         # GPT-2 Small; or 'EleutherAI/pythia-70m-deduped'
        'layer': layer,                  
        'data_path': 'wikitext2_train.txt',            # 'wikitext2_train.txt'; None = built-in sample sentences
        'max_length': 32,             # tokens per training window
        'd_hidden': 2048,             # SAE hidden size (~2.7x d_model for GPT-2)
        'sparsity_penalty': sparsity_penalty,  
        'lr': 0.001,
        'batch_size': 32,
        'epochs': epochs,                 # loss plateaus by ~epoch 10
        'device': ('cuda' if torch.cuda.is_available()
           else 'mps' if torch.backends.mps.is_available()
           else 'cpu'),
    }
    config['sae_path'] = f"sae_layer{config['layer']}.pt"
    config['out_dir'] = run_dir(config['layer'])

    print(f"Using device: {config['device']}")
    print(f"Layer {config['layer']} | lambda {config['sparsity_penalty']} | epochs {config['epochs']}")

    # 1. Initialize components
    print("\n=== Step 1: Loading Transformer Model ===")
    extractor = TransformerActivationExtractor(
        model_name=config['model_name'],
        device=config['device'],
        layer=config['layer']
    )
    config['d_model'] = extractor.d_model  # 768 for GPT-2, 512 for Pythia-70M

    print("\n=== Step 2: Loading Dataset ===")
    dataset = WikiTextDataset(
        tokenizer=extractor.tokenizer,
        max_length=config['max_length'],
        data_path=config['data_path']
    )
    print(f"{len(dataset)} training windows of {config['max_length']} tokens")

    print("\n=== Step 3: Initializing Sparse Autoencoder ===")
    sae = SparseAutoencoder(
        d_model=config['d_model'],
        d_hidden=config['d_hidden'],
        sparsity_penalty=config['sparsity_penalty']
    )

    print(f"SAE Architecture: {config['d_model']} -> {config['d_hidden']} -> {config['d_model']}")

    # 2. Train the SAE
    print("\n=== Step 4: Training Sparse Autoencoder ===")
    trainer = SparseAutoencoderTrainer(
        sae=sae,
        extractor=extractor,
        dataset=dataset,
        device=config['device'],
        lr=config['lr'],
        batch_size=config['batch_size'],
        epochs=config['epochs'],
        sparsity_lambda=config['sparsity_penalty']
    )

    # Train once and save; later runs load the saved SAE and skip training.
    
    if os.path.exists(config['sae_path']):
        print(f"Loading trained SAE from {config['sae_path']} (delete it to retrain)")
        sae.load_state_dict(torch.load(config['sae_path'], map_location=config['device']))
        history = None
    else:
        history = trainer.train(verbose=True)
        if config['epochs'] >= 10:          # don't save 1-epoch λ pilots
            torch.save(sae.state_dict(), config['sae_path'])

    # 3. Analyze features
    print("\n=== Step 5: Feature Analysis ===")

    # Windows spread across the whole corpus (the first windows are all one article).
    # 64 windows for ranking features / measuring reconstruction; 3 of them for the heatmaps.
    spread = torch.linspace(0, len(dataset) - 1, min(64, len(dataset))).long().tolist()
    analysis_input = torch.stack([dataset[i] for i in spread]).to(config['device'])
    sample_input = analysis_input[::max(1, len(spread) // 3)][:3]

    # Get raw activations (for the plots)
    sae.eval()
    with torch.no_grad():
        raw_activations = extractor.get_residual_stream(sample_input)[:, 1:, :]
        raw_activations = raw_activations.reshape(-1, config['d_model'])

        # Get SAE latent features
        sae_latent = sae.get_feature_activations(raw_activations)

    # Get feature importance
    feature_importance = trainer.get_feature_importance(analysis_input, top_k=20)

    print("\nTop 20 Most Important Features:")
    for feat_id, importance in zip(feature_importance['feature_id'],
                                   feature_importance['importance']):
        print(f"  Feature {feat_id}: {importance:.4f}")

    # 4. Visualizations
    print("\n=== Step 6: Generating Visualizations ===")

    # Training history (only when we trained this run)
    if history is not None:
        save_path=os.path.join(config['out_dir'], 'training_history.png') 
        FeatureVisualizer.plot_training_history(history, save_path=save_path)

    # Feature activations
    FeatureVisualizer.plot_feature_activations(
        sae_latent,
        feature_ids=feature_importance['feature_id'][:10],
        save_path=os.path.join(config['out_dir'], 'feature_activations.png')
    )

    # Compare raw vs SAE
    FeatureVisualizer.compare_raw_vs_sae(
        raw_activations,
        sae_latent,
        feature_ids=feature_importance['feature_id'][:15],
        save_path=os.path.join(config['out_dir'], 'raw_vs_sae.png') 
    )

    for f in feature_importance['feature_id'][:5]:
        print(f"\n--- SAE feature {f} ---")
        top_activating_examples(extractor, dataset, f, sae=sae)

    top_neurons = torch.topk(raw_activations.abs().mean(0), 5).indices.tolist()
    for n in top_neurons:
        for s in (1, -1):
            print(f"\n--- Raw neuron {n} ({'positive' if s > 0 else 'negative'} end) ---")
            top_activating_examples(extractor, dataset, n, sign=s)

    # Reconstruction quality and sparsity on the 64 spread-out windows
    with torch.no_grad():
        x = extractor.get_residual_stream(analysis_input)[:, 1:, :].reshape(-1, config['d_model'])
        latent, recon, _ = sae(x)
        fve = 1 - ((recon - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
        l0 = (latent > 0).float().sum(-1).mean()
    print(f"\nFraction of variance explained: {fve:.3f}")   # aim for > ~0.8 while staying sparse
    print(f"Active features per token: {l0:.1f} of {config['d_hidden']}")

    # 5. Knowledge categories: which SAE features / raw neurons are selective for each?
    categories = CATEGORIES

    print("\n=== Category-selective SAE features ===")
    sae_found = category_features(extractor, categories, sae=sae)
    print("\n=== Category-selective raw neurons ===")
    raw_found = category_features(extractor, categories)

    # Check the top 2 units per category against the whole WikiText corpus
    for name in categories:
        for f in sae_found[name][:2]:
            print(f"\n--- [{name}] SAE feature {f} ---")
            top_activating_examples(extractor, dataset, f, sae=sae)
        for n in raw_found[name][:2]:
            print(f"\n--- [{name}] Raw neuron {n} ---")
            top_activating_examples(extractor, dataset, n)

    return sae, trainer, history


class Tee:
    """Send print() output to the screen and a log file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == '__main__':
    import sys
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--layer', type=int, default=6)
    parser.add_argument('--lam', type=float, default=0.005)
    parser.add_argument('--epochs', type=int, default=10) 
    args = parser.parse_args()

    # Everything printed also goes to runs/layer_XX/results.txt (overwritten each run).
    # tqdm progress bars go to stderr, so they stay out of the file.
    with open(os.path.join(run_dir(args.layer), 'results.txt'), 'w', encoding='utf-8') as log:
        sys.stdout = Tee(sys.__stdout__, log)
        try:
            sae, trainer, history = main(layer=args.layer,
                                         sparsity_penalty=args.lam,
                                         epochs=args.epochs)
        finally:
            sys.stdout = sys.__stdout__
