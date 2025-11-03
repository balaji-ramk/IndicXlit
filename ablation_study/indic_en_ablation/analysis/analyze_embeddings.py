"""
Embedding Analysis and Hierarchical Clustering for Language Grouping

This script analyzes the trained multilingual model to determine optimal
language groupings for the second configuration (multiple language-specific models).

It performs:
1. Extracts character/token embeddings from the trained model
2. Computes language-specific representations
3. Performs hierarchical clustering
4. Visualizes dendrograms
5. Recommends language groups based on clustering

Usage:
    python analyze_embeddings.py [--model_path PATH] [--n_groups N]
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Language information
LANGUAGES = {
    'as': 'Assamese',
    'bn': 'Bengali',
    'brx': 'Bodo',
    'gom': 'Konkani',
    'gu': 'Gujarati',
    'hi': 'Hindi',
    'kn': 'Kannada',
    'ks': 'Kashmiri',
    'mai': 'Maithili',
    'ml': 'Malayalam',
    'mni': 'Manipuri',
    'mr': 'Marathi',
    'ne': 'Nepali',
    'or': 'Odia',
    'pa': 'Punjabi',
    'sa': 'Sanskrit',
    'sd': 'Sindhi',
    'si': 'Sinhala',
    'ta': 'Tamil',
    'te': 'Telugu',
    'ur': 'Urdu'
}

# Script families (for reference/validation)
SCRIPT_FAMILIES = {
    'Devanagari': ['hi', 'mr', 'ne', 'sa', 'mai'],
    'Bengali-Assamese': ['as', 'bn'],
    'Gujarati': ['gu'],
    'Gurmukhi': ['pa'],
    'Kannada': ['kn'],
    'Malayalam': ['ml'],
    'Odia': ['or'],
    'Tamil': ['ta'],
    'Telugu': ['te'],
    'Sinhala': ['si'],
    'Perso-Arabic': ['ur', 'ks', 'sd'],
    'Other': ['brx', 'gom', 'mni']
}


def load_checkpoint(model_path):
    """Load model checkpoint"""
    print(f"Loading checkpoint from: {model_path}")
    
    if not Path(model_path).exists():
        print(f"❌ Error: Model checkpoint not found at {model_path}")
        sys.exit(1)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    print(f"✓ Checkpoint loaded successfully")
    
    return checkpoint


def load_vocabulary(vocab_path):
    """Load vocabulary from dictionary file"""
    print(f"Loading vocabulary from: {vocab_path}")
    
    vocab = {}
    with open(vocab_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 2:
                    token = parts[0]
                    count = int(parts[1])
                    vocab[token] = count
    
    print(f"✓ Loaded vocabulary with {len(vocab)} tokens")
    return vocab


def extract_embeddings(checkpoint):
    """Extract embedding matrices from model"""
    print("\nExtracting embeddings from model...")
    
    model_state = checkpoint['model']
    
    # Get encoder and decoder embeddings
    encoder_embed = model_state.get('encoder.embed_tokens.weight', None)
    decoder_embed = model_state.get('decoder.embed_tokens.weight', None)
    
    if encoder_embed is None:
        print("❌ Error: Could not find encoder embeddings in checkpoint")
        sys.exit(1)
    
    print(f"✓ Encoder embeddings shape: {encoder_embed.shape}")
    if decoder_embed is not None:
        print(f"✓ Decoder embeddings shape: {decoder_embed.shape}")
    
    return encoder_embed.numpy(), decoder_embed.numpy() if decoder_embed is not None else None


def compute_language_representations(embeddings, vocab, languages):
    """
    Compute language-specific representations
    
    Strategy: Average embeddings of all characters/tokens from each script
    """
    print("\nComputing language-specific representations...")
    
    lang_representations = {}
    
    # For Indic scripts, we can identify script-specific Unicode ranges
    # This is a simplified approach - you may need to refine based on actual data
    
    # Unicode ranges for Indic scripts (approximate)
    SCRIPT_RANGES = {
        'as': (0x0980, 0x09FF),  # Bengali-Assamese
        'bn': (0x0980, 0x09FF),
        'hi': (0x0900, 0x097F),  # Devanagari
        'mr': (0x0900, 0x097F),
        'ne': (0x0900, 0x097F),
        'sa': (0x0900, 0x097F),
        'mai': (0x0900, 0x097F),
        'gu': (0x0A80, 0x0AFF),  # Gujarati
        'pa': (0x0A00, 0x0A7F),  # Gurmukhi
        'or': (0x0B00, 0x0B7F),  # Odia
        'ta': (0x0B80, 0x0BFF),  # Tamil
        'te': (0x0C00, 0x0C7F),  # Telugu
        'kn': (0x0C80, 0x0CFF),  # Kannada
        'ml': (0x0D00, 0x0D7F),  # Malayalam
        'si': (0x0D80, 0x0DFF),  # Sinhala
        'ur': (0x0600, 0x06FF),  # Arabic (for Urdu)
        'ks': (0x0600, 0x06FF),
        'sd': (0x0600, 0x06FF),
    }
    
    # Convert vocab to list with indices
    vocab_list = list(vocab.keys())
    
    for lang_code in languages:
        if lang_code not in SCRIPT_RANGES:
            # For languages without defined ranges, use simple heuristic
            # or skip if not enough data
            print(f"  ⚠ Warning: No script range defined for {lang_code}, using all embeddings")
            lang_representations[lang_code] = embeddings.mean(axis=0)
            continue
        
        start_code, end_code = SCRIPT_RANGES[lang_code]
        
        # Find tokens in this Unicode range
        matching_indices = []
        for idx, token in enumerate(vocab_list):
            if len(token) > 0 and start_code <= ord(token[0]) <= end_code:
                matching_indices.append(idx)
        
        if len(matching_indices) == 0:
            print(f"  ⚠ Warning: No tokens found for {lang_code}, using mean embedding")
            lang_representations[lang_code] = embeddings.mean(axis=0)
        else:
            # Average embeddings of matching tokens
            lang_embed = embeddings[matching_indices].mean(axis=0)
            lang_representations[lang_code] = lang_embed
            print(f"  ✓ {lang_code}: {len(matching_indices)} tokens")
    
    return lang_representations


def perform_hierarchical_clustering(lang_representations, method='ward'):
    """Perform hierarchical clustering on language representations"""
    print(f"\nPerforming hierarchical clustering (method: {method})...")
    
    lang_codes = sorted(lang_representations.keys())
    embeddings_matrix = np.array([lang_representations[lang] for lang in lang_codes])
    
    # Compute linkage matrix
    linkage_matrix = linkage(embeddings_matrix, method=method)
    
    print(f"✓ Clustering completed")
    
    return linkage_matrix, lang_codes


def plot_dendrogram(linkage_matrix, lang_codes, output_path, n_clusters=None):
    """Plot and save dendrogram"""
    print(f"\nPlotting dendrogram...")
    
    plt.figure(figsize=(14, 8))
    
    # Create dendrogram
    dendrogram_data = dendrogram(
        linkage_matrix,
        labels=[f"{code} ({LANGUAGES.get(code, code)})" for code in lang_codes],
        leaf_rotation=90,
        leaf_font_size=10
    )
    
    plt.title('Hierarchical Clustering of Indic Languages\n(Based on Character Embeddings)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Language', fontsize=12)
    plt.ylabel('Distance', fontsize=12)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Dendrogram saved to: {output_path}")
    
    plt.close()


def plot_similarity_matrix(lang_representations, lang_codes, output_path):
    """Plot pairwise similarity matrix"""
    print(f"\nPlotting similarity matrix...")
    
    embeddings_matrix = np.array([lang_representations[lang] for lang in lang_codes])
    
    # Compute pairwise distances
    distances = squareform(pdist(embeddings_matrix, metric='cosine'))
    similarities = 1 - distances
    
    # Plot heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        similarities,
        xticklabels=[f"{code}" for code in lang_codes],
        yticklabels=[f"{code} ({LANGUAGES.get(code, code)})" for code in lang_codes],
        cmap='YlOrRd',
        annot=True,
        fmt='.2f',
        cbar_kws={'label': 'Cosine Similarity'}
    )
    plt.title('Language Similarity Matrix\n(Based on Character Embeddings)', 
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Similarity matrix saved to: {output_path}")
    
    plt.close()
    
    return similarities


def plot_2d_projection(lang_representations, lang_codes, output_path):
    """Plot 2D projection using t-SNE or PCA"""
    print(f"\nComputing 2D projection...")
    
    embeddings_matrix = np.array([lang_representations[lang] for lang in lang_codes])
    
    # Use t-SNE for visualization
    if len(lang_codes) > 3:
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, len(lang_codes)-1))
        embeddings_2d = tsne.fit_transform(embeddings_matrix)
    else:
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(embeddings_matrix)
    
    # Plot
    plt.figure(figsize=(12, 10))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], s=200, alpha=0.6)
    
    for i, lang_code in enumerate(lang_codes):
        plt.annotate(
            f"{lang_code}\n({LANGUAGES.get(lang_code, lang_code)})",
            (embeddings_2d[i, 0], embeddings_2d[i, 1]),
            fontsize=9,
            ha='center'
        )
    
    plt.title('2D Projection of Language Embeddings\n(t-SNE)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Dimension 1', fontsize=12)
    plt.ylabel('Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 2D projection saved to: {output_path}")
    
    plt.close()


def recommend_groups(linkage_matrix, lang_codes, n_groups):
    """Recommend language groups based on clustering"""
    print(f"\n{'='*60}")
    print(f"Recommending {n_groups} language groups...")
    print(f"{'='*60}")
    
    # Get cluster assignments
    cluster_labels = fcluster(linkage_matrix, n_groups, criterion='maxclust')
    
    # Group languages by cluster
    groups = defaultdict(list)
    for lang_code, cluster_id in zip(lang_codes, cluster_labels):
        groups[cluster_id].append(lang_code)
    
    # Print recommendations
    recommendations = {}
    for group_id in sorted(groups.keys()):
        group_langs = sorted(groups[group_id])
        group_name = f"group_{group_id}"
        recommendations[group_name] = group_langs
        
        print(f"\n{group_name.upper().replace('_', ' ')}:")
        print(f"  Languages: {', '.join(group_langs)}")
        print(f"  Full names: {', '.join([LANGUAGES.get(lang, lang) for lang in group_langs])}")
        print(f"  Size: {len(group_langs)} languages")
    
    print(f"\n{'='*60}")
    
    return recommendations


def save_recommendations(recommendations, output_path):
    """Save group recommendations to JSON file"""
    print(f"\nSaving recommendations to: {output_path}")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(recommendations, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Recommendations saved")


def main():
    parser = argparse.ArgumentParser(description='Analyze embeddings and cluster languages')
    parser.add_argument('--model_path', type=str, 
                       default='../config1_multilingual/transformer/checkpoint_best.pt',
                       help='Path to trained model checkpoint')
    parser.add_argument('--vocab_path', type=str,
                       default='../config1_multilingual/corpus-bin/dict.mlt.txt',
                       help='Path to vocabulary file')
    parser.add_argument('--n_groups', type=int, default=4,
                       help='Number of language groups to create')
    parser.add_argument('--output_dir', type=str, default='.',
                       help='Output directory for plots and results')
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent
    model_path = script_dir / args.model_path
    vocab_path = script_dir / args.vocab_path
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Language Clustering Analysis")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Vocabulary: {vocab_path}")
    print(f"Target groups: {args.n_groups}")
    print(f"Output: {output_dir}")
    print("="*60)
    
    # Load checkpoint and vocabulary
    checkpoint = load_checkpoint(model_path)
    vocab = load_vocabulary(vocab_path)
    
    # Extract embeddings
    encoder_embed, decoder_embed = extract_embeddings(checkpoint)
    
    # Use encoder embeddings (source side = Indic scripts)
    embeddings = encoder_embed
    
    # Compute language-specific representations
    lang_representations = compute_language_representations(
        embeddings, vocab, list(LANGUAGES.keys())
    )
    
    # Perform hierarchical clustering
    linkage_matrix, lang_codes = perform_hierarchical_clustering(lang_representations)
    
    # Generate visualizations
    plot_dendrogram(
        linkage_matrix, lang_codes, 
        output_dir / 'dendrogram.png',
        n_clusters=args.n_groups
    )
    
    similarities = plot_similarity_matrix(
        lang_representations, lang_codes,
        output_dir / 'similarity_matrix.png'
    )
    
    plot_2d_projection(
        lang_representations, lang_codes,
        output_dir / '2d_projection.png'
    )
    
    # Recommend groups
    recommendations = recommend_groups(linkage_matrix, lang_codes, args.n_groups)
    
    # Save recommendations
    save_recommendations(recommendations, output_dir / 'language_groups.json')
    
    print("\n" + "="*60)
    print("✓ Analysis complete!")
    print("="*60)
    print("\nGenerated files:")
    print(f"  - {output_dir / 'dendrogram.png'}")
    print(f"  - {output_dir / 'similarity_matrix.png'}")
    print(f"  - {output_dir / '2d_projection.png'}")
    print(f"  - {output_dir / 'language_groups.json'}")
    print("\nNext steps:")
    print("1. Review the dendrogram and similarity matrix")
    print("2. Adjust n_groups if needed and re-run")
    print("3. Once satisfied, run: python create_language_group_configs.py")


if __name__ == '__main__':
    main()

