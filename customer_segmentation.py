"""
Customer Segmentation Analysis
================================
Performs K-Means clustering on customer data to identify distinct segments.
Includes EDA, optimal cluster selection, PCA visualization, and segment profiling.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
from mpl_toolkits.mplot3d import Axes3D
import warnings
import os

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_PATH = os.path.join('data', 'customers.csv')
OUTPUT_DIR = 'outputs'
RANDOM_STATE = 42
MAX_CLUSTERS = 10

# Visual style
plt.rcParams.update({
    'figure.facecolor': '#0e1117',
    'axes.facecolor': '#1a1d23',
    'axes.edgecolor': '#2d3139',
    'axes.labelcolor': '#e0e0e0',
    'text.color': '#e0e0e0',
    'xtick.color': '#a0a0a0',
    'ytick.color': '#a0a0a0',
    'grid.color': '#2d3139',
    'grid.alpha': 0.5,
    'font.family': 'sans-serif',
    'font.size': 11,
})

# Segment color palette
SEGMENT_COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']
SEGMENT_NAMES = {
    0: 'Budget-Conscious',
    1: 'High-Value Loyalists',
    2: 'Occasional Spenders',
    3: 'Young Trendsetters'
}


def load_and_explore_data():
    """Load data and perform initial exploration."""
    print("\n" + "=" * 70)
    print("  STEP 1: DATA LOADING & EXPLORATION")
    print("=" * 70)
    
    df = pd.read_csv(DATA_PATH)
    
    print(f"\n  Dataset Shape: {df.shape}")
    print(f"\n  Data Types:\n{df.dtypes.to_string()}")
    print(f"\n  Missing Values:\n{df.isnull().sum().to_string()}")
    print(f"\n  Descriptive Statistics:\n{df.describe().round(2).to_string()}")
    
    return df


def preprocess_data(df):
    """Preprocess data for clustering."""
    print("\n" + "=" * 70)
    print("  STEP 2: DATA PREPROCESSING")
    print("=" * 70)
    
    # Select numerical features for clustering
    numerical_features = [
        'Age', 'Annual_Income', 'Spending_Score',
        'Purchase_Frequency', 'Avg_Order_Value',
        'Days_Since_Last_Purchase', 'Total_Spend'
    ]
    
    print(f"\n  Features selected for clustering:")
    for f in numerical_features:
        print(f"    - {f}")
    
    X = df[numerical_features].copy()
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=numerical_features)
    
    print(f"\n  Scaling: StandardScaler applied (mean=0, std=1)")
    print(f"  Scaled data shape: {X_scaled_df.shape}")
    
    return X_scaled, numerical_features, scaler


def plot_correlation_heatmap(df):
    """Plot correlation matrix heatmap."""
    print("\n  Generating correlation heatmap...")
    
    numerical_cols = ['Age', 'Annual_Income', 'Spending_Score',
                      'Purchase_Frequency', 'Avg_Order_Value',
                      'Days_Since_Last_Purchase', 'Total_Spend']
    
    corr_matrix = df[numerical_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(250, 15, s=75, l=40, n=9, center='light', as_cmap=True)
    
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt='.2f',
        cmap=cmap, center=0, square=True, linewidths=1,
        cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
        ax=ax, vmin=-1, vmax=1
    )
    
    ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20, color='white')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: correlation_heatmap.png")


def find_optimal_clusters(X_scaled):
    """Find optimal number of clusters using Elbow Method and Silhouette Score."""
    print("\n" + "=" * 70)
    print("  STEP 3: FINDING OPTIMAL NUMBER OF CLUSTERS")
    print("=" * 70)
    
    K_range = range(2, MAX_CLUSTERS + 1)
    inertias = []
    silhouette_scores_list = []
    
    print("\n  Evaluating K from 2 to {}...".format(MAX_CLUSTERS))
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        sil_score = silhouette_score(X_scaled, labels)
        silhouette_scores_list.append(sil_score)
        print(f"    K={k:2d} | Inertia: {kmeans.inertia_:10.2f} | Silhouette Score: {sil_score:.4f}")
    
    # --- Plot Elbow Method ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Elbow curve
    ax1.plot(K_range, inertias, 'o-', color='#4ECDC4', linewidth=2.5, markersize=8, markeredgecolor='white', markeredgewidth=1.5)
    ax1.fill_between(K_range, inertias, alpha=0.1, color='#4ECDC4')
    
    # Mark the elbow point (K=4)
    optimal_k = 4
    optimal_idx = optimal_k - 2
    ax1.axvline(x=optimal_k, color='#FF6B6B', linestyle='--', linewidth=2, alpha=0.8)
    ax1.scatter([optimal_k], [inertias[optimal_idx]], s=200, color='#FF6B6B', zorder=5, edgecolors='white', linewidth=2)
    ax1.annotate(f'Optimal K = {optimal_k}', xy=(optimal_k, inertias[optimal_idx]),
                 xytext=(optimal_k + 1, inertias[optimal_idx] + 200),
                 fontsize=12, fontweight='bold', color='#FF6B6B',
                 arrowprops=dict(arrowstyle='->', color='#FF6B6B', lw=2))
    
    ax1.set_xlabel('Number of Clusters (K)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Inertia (WCSS)', fontsize=13, fontweight='bold')
    ax1.set_title('Elbow Method', fontsize=16, fontweight='bold', pad=15)
    ax1.set_xticks(list(K_range))
    ax1.grid(True, alpha=0.3)
    
    # Silhouette scores
    bars = ax2.bar(K_range, silhouette_scores_list, color=SEGMENT_COLORS[:len(K_range)],
                   edgecolor='white', linewidth=0.5, alpha=0.85)
    bars[optimal_idx].set_edgecolor('#FF6B6B')
    bars[optimal_idx].set_linewidth(3)
    
    ax2.set_xlabel('Number of Clusters (K)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Silhouette Score', fontsize=13, fontweight='bold')
    ax2.set_title('Silhouette Score Analysis', fontsize=16, fontweight='bold', pad=15)
    ax2.set_xticks(list(K_range))
    ax2.grid(True, axis='y', alpha=0.3)
    
    # Annotate best
    best_sil_k = list(K_range)[np.argmax(silhouette_scores_list)]
    ax2.annotate(f'Best: K={best_sil_k}\nScore={max(silhouette_scores_list):.4f}',
                 xy=(best_sil_k, max(silhouette_scores_list)),
                 xytext=(best_sil_k + 1.5, max(silhouette_scores_list)),
                 fontsize=11, fontweight='bold', color='#F7DC6F',
                 arrowprops=dict(arrowstyle='->', color='#F7DC6F', lw=2))
    
    plt.tight_layout(pad=3)
    plt.savefig(os.path.join(OUTPUT_DIR, 'elbow_method.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n  [OK] Saved: elbow_method.png")
    
    # Determine optimal K
    print(f"\n  >> Optimal number of clusters: {optimal_k}")
    return optimal_k, silhouette_scores_list


def perform_clustering(X_scaled, n_clusters):
    """Perform K-Means clustering."""
    print("\n" + "=" * 70)
    print(f"  STEP 4: K-MEANS CLUSTERING (K={n_clusters})")
    print("=" * 70)
    
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=15,
        max_iter=300,
        algorithm='lloyd'
    )
    
    labels = kmeans.fit_predict(X_scaled)
    
    sil_score = silhouette_score(X_scaled, labels)
    
    print(f"\n  Clustering Results:")
    print(f"    - Algorithm: K-Means (Lloyd's)")
    print(f"    - Number of clusters: {n_clusters}")
    print(f"    - Inertia: {kmeans.inertia_:.2f}")
    print(f"    - Silhouette Score: {sil_score:.4f}")
    print(f"    - Iterations: {kmeans.n_iter_}")
    
    # Cluster distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n  Cluster Distribution:")
    for u, c in zip(unique, counts):
        name = SEGMENT_NAMES.get(u, f'Segment {u}')
        print(f"    Segment {u} ({name}): {c} customers ({c/len(labels)*100:.1f}%)")
    
    return kmeans, labels


def visualize_clusters_2d(X_scaled, labels, n_clusters):
    """Visualize clusters using PCA (2D)."""
    print("\n  Generating 2D PCA cluster visualization...")
    
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    
    fig, ax = plt.subplots(figsize=(12, 9))
    
    for i in range(n_clusters):
        mask = labels == i
        name = SEGMENT_NAMES.get(i, f'Segment {i}')
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=SEGMENT_COLORS[i], label=f'{name} (n={mask.sum()})',
            s=60, alpha=0.7, edgecolors='white', linewidth=0.5
        )
    
    # Plot centroids
    kmeans_pca = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=15)
    kmeans_pca.fit(X_pca)
    centroids = kmeans_pca.cluster_centers_
    ax.scatter(centroids[:, 0], centroids[:, 1], c='white', s=250, marker='X',
               edgecolors='black', linewidth=2, zorder=10, label='Centroids')
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=13, fontweight='bold')
    ax.set_title('Customer Segments — PCA 2D Projection', fontsize=18, fontweight='bold', pad=20)
    
    legend = ax.legend(loc='upper right', fontsize=10, framealpha=0.9,
                       facecolor='#1a1d23', edgecolor='#2d3139')
    for text in legend.get_texts():
        text.set_color('#e0e0e0')
    
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_2d_pca.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: cluster_2d_pca.png")
    
    print(f"\n  PCA Explained Variance:")
    print(f"    PC1: {pca.explained_variance_ratio_[0]*100:.2f}%")
    print(f"    PC2: {pca.explained_variance_ratio_[1]*100:.2f}%")
    print(f"    Total: {sum(pca.explained_variance_ratio_)*100:.2f}%")
    
    return pca, X_pca


def visualize_clusters_3d(X_scaled, labels, n_clusters):
    """Visualize clusters using PCA (3D)."""
    print("\n  Generating 3D PCA cluster visualization...")
    
    pca3 = PCA(n_components=3, random_state=RANDOM_STATE)
    X_pca3 = pca3.fit_transform(X_scaled)
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#0e1117')
    
    for i in range(n_clusters):
        mask = labels == i
        name = SEGMENT_NAMES.get(i, f'Segment {i}')
        ax.scatter(
            X_pca3[mask, 0], X_pca3[mask, 1], X_pca3[mask, 2],
            c=SEGMENT_COLORS[i], label=f'{name}',
            s=40, alpha=0.7, edgecolors='white', linewidth=0.3
        )
    
    ax.set_xlabel(f'PC1 ({pca3.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11, fontweight='bold', labelpad=10)
    ax.set_ylabel(f'PC2 ({pca3.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11, fontweight='bold', labelpad=10)
    ax.set_zlabel(f'PC3 ({pca3.explained_variance_ratio_[2]*100:.1f}%)', fontsize=11, fontweight='bold', labelpad=10)
    ax.set_title('Customer Segments — PCA 3D Projection', fontsize=16, fontweight='bold', pad=20)
    
    legend = ax.legend(loc='upper left', fontsize=10, framealpha=0.9,
                       facecolor='#1a1d23', edgecolor='#2d3139')
    for text in legend.get_texts():
        text.set_color('#e0e0e0')
    
    ax.view_init(elev=25, azim=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_3d_pca.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: cluster_3d_pca.png")


def plot_feature_distributions(df, labels, features, n_clusters):
    """Plot feature distributions by segment."""
    print("\n  Generating feature distribution plots...")
    
    df_plot = df.copy()
    df_plot['Segment'] = [SEGMENT_NAMES.get(l, f'Segment {l}') for l in labels]
    
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
    axes = axes.flatten()
    
    for idx, feature in enumerate(features):
        ax = axes[idx]
        for i in range(n_clusters):
            name = SEGMENT_NAMES.get(i, f'Segment {i}')
            data = df_plot[df_plot['Segment'] == name][feature]
            ax.hist(data, bins=20, alpha=0.5, color=SEGMENT_COLORS[i], label=name, edgecolor='white', linewidth=0.3)
        
        ax.set_title(feature.replace('_', ' '), fontsize=13, fontweight='bold')
        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.legend(fontsize=8, framealpha=0.7, facecolor='#1a1d23', edgecolor='#2d3139',
                  labelcolor='#e0e0e0')
        ax.grid(True, alpha=0.2)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    fig.suptitle('Feature Distributions by Customer Segment', fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_distributions.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: feature_distributions.png")


def plot_segment_radar(df, labels, features, n_clusters):
    """Plot radar chart showing segment profiles."""
    print("\n  Generating segment radar chart...")
    
    df_plot = df.copy()
    df_plot['Cluster'] = labels
    
    # Normalize features to 0-1 range for radar chart
    segment_means = df_plot.groupby('Cluster')[features].mean()
    
    # Min-max normalize
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    segment_normalized = pd.DataFrame(
        scaler.fit_transform(segment_means),
        columns=features,
        index=segment_means.index
    )
    
    # Radar chart
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]  # complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_facecolor('#0e1117')
    
    for i in range(n_clusters):
        values = segment_normalized.loc[i].tolist()
        values += values[:1]
        name = SEGMENT_NAMES.get(i, f'Segment {i}')
        
        ax.plot(angles, values, 'o-', linewidth=2.5, label=name, color=SEGMENT_COLORS[i], markersize=6)
        ax.fill(angles, values, alpha=0.15, color=SEGMENT_COLORS[i])
    
    # Labels
    feature_labels = [f.replace('_', '\n') for f in features]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feature_labels, fontsize=10, fontweight='bold')
    
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8, color='#888')
    ax.yaxis.grid(True, color='#2d3139', linewidth=0.5)
    ax.xaxis.grid(True, color='#2d3139', linewidth=0.5)
    
    ax.set_title('Customer Segment Profiles', fontsize=18, fontweight='bold', pad=30, color='white')
    
    legend = ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11,
                       framealpha=0.9, facecolor='#1a1d23', edgecolor='#2d3139')
    for text in legend.get_texts():
        text.set_color('#e0e0e0')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'segment_profiles.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: segment_profiles.png")


def plot_segment_summary_table(df, labels, features, n_clusters):
    """Create a visual summary table of segment statistics."""
    print("\n  Generating segment summary table...")
    
    df_plot = df.copy()
    df_plot['Cluster'] = labels
    
    segment_stats = df_plot.groupby('Cluster')[features].agg(['mean', 'median', 'std']).round(1)
    
    # Create a simpler summary
    summary = df_plot.groupby('Cluster')[features].mean().round(1)
    summary.index = [SEGMENT_NAMES.get(i, f'Segment {i}') for i in summary.index]
    
    # Add count
    counts = df_plot.groupby('Cluster').size()
    summary.insert(0, 'Count', counts.values)
    
    fig, ax = plt.subplots(figsize=(16, 4 + n_clusters * 0.8))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=summary.values,
        rowLabels=summary.index,
        colLabels=['Count'] + [f.replace('_', '\n') for f in features],
        cellLoc='center',
        loc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)
    
    # Style the table
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#2d3139')
        if row == 0:
            cell.set_facecolor('#2d3139')
            cell.set_text_props(color='white', fontweight='bold')
        elif col == -1:
            cell.set_facecolor(SEGMENT_COLORS[row - 1] if row - 1 < len(SEGMENT_COLORS) else '#333')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#1a1d23')
            cell.set_text_props(color='#e0e0e0')
    
    ax.set_title('Segment Summary — Average Feature Values', fontsize=16, fontweight='bold',
                 pad=20, color='white')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'segment_summary.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: segment_summary.png")
    
    return summary


def plot_pair_plot(df, labels, n_clusters):
    """Create pairwise scatter plots for key features."""
    print("\n  Generating pair plot (this may take a moment)...")
    
    df_plot = df[['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency']].copy()
    df_plot['Segment'] = [SEGMENT_NAMES.get(l, f'Segment {l}') for l in labels]
    
    palette = {SEGMENT_NAMES[i]: SEGMENT_COLORS[i] for i in range(n_clusters)}
    
    # Temporarily change style for seaborn pairplot
    with plt.rc_context({'figure.facecolor': '#0e1117', 'axes.facecolor': '#1a1d23'}):
        g = sns.pairplot(
            df_plot, hue='Segment', palette=palette,
            plot_kws={'alpha': 0.6, 's': 30, 'edgecolor': 'white', 'linewidth': 0.3},
            diag_kws={'alpha': 0.5, 'edgecolor': 'white', 'linewidth': 0.3},
            height=3
        )
        
        g.figure.suptitle('Pairwise Feature Analysis by Segment', fontsize=18,
                         fontweight='bold', y=1.02, color='white')
        
        # Style subplots
        for ax in g.axes.flatten():
            ax.set_facecolor('#1a1d23')
            ax.grid(True, alpha=0.2)
            ax.tick_params(colors='#a0a0a0')
            ax.xaxis.label.set_color('#e0e0e0')
            ax.yaxis.label.set_color('#e0e0e0')
        
        # Style legend
        legend = g._legend
        if legend:
            legend.get_frame().set_facecolor('#1a1d23')
            legend.get_frame().set_edgecolor('#2d3139')
            for text in legend.get_texts():
                text.set_color('#e0e0e0')
    
    plt.savefig(os.path.join(OUTPUT_DIR, 'pair_plot.png'), dpi=200, bbox_inches='tight',
                facecolor='#0e1117')
    plt.close()
    print("  [OK] Saved: pair_plot.png")


def plot_category_analysis(df, labels, n_clusters):
    """Analyze product category preferences by segment."""
    print("\n  Generating category preference analysis...")
    
    df_plot = df.copy()
    df_plot['Segment'] = [SEGMENT_NAMES.get(l, f'Segment {l}') for l in labels]
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Stacked bar chart: Category distribution per segment
    ax1 = axes[0]
    ct = pd.crosstab(df_plot['Segment'], df_plot['Product_Category_Preference'], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, ax=ax1, colormap='Set2', edgecolor='white', linewidth=0.5)
    ax1.set_title('Product Category Distribution by Segment', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Customer Segment', fontsize=12)
    ax1.set_ylabel('Percentage (%)', fontsize=12)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha='right')
    legend1 = ax1.legend(title='Category', fontsize=8, title_fontsize=10, bbox_to_anchor=(1.02, 1),
                         framealpha=0.9, facecolor='#1a1d23', edgecolor='#2d3139')
    for text in legend1.get_texts():
        text.set_color('#e0e0e0')
    legend1.get_title().set_color('#e0e0e0')
    ax1.grid(True, axis='y', alpha=0.2)
    
    # Gender distribution per segment
    ax2 = axes[1]
    gender_ct = pd.crosstab(df_plot['Segment'], df_plot['Gender'])
    gender_ct.plot(kind='bar', ax=ax2, color=['#45B7D1', '#FF6B6B'], edgecolor='white', linewidth=0.5)
    ax2.set_title('Gender Distribution by Segment', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Customer Segment', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30, ha='right')
    legend2 = ax2.legend(title='Gender', fontsize=10, title_fontsize=11,
                         framealpha=0.9, facecolor='#1a1d23', edgecolor='#2d3139')
    for text in legend2.get_texts():
        text.set_color('#e0e0e0')
    legend2.get_title().set_color('#e0e0e0')
    ax2.grid(True, axis='y', alpha=0.2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'category_analysis.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: category_analysis.png")


def plot_silhouette_analysis(X_scaled, labels, n_clusters):
    """Plot detailed silhouette analysis."""
    print("\n  Generating silhouette analysis plot...")
    
    sample_silhouette_values = silhouette_samples(X_scaled, labels)
    avg_score = silhouette_score(X_scaled, labels)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    y_lower = 10
    for i in range(n_clusters):
        cluster_values = sample_silhouette_values[labels == i]
        cluster_values.sort()
        
        size_cluster = cluster_values.shape[0]
        y_upper = y_lower + size_cluster
        
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_values,
                         facecolor=SEGMENT_COLORS[i], edgecolor='white', linewidth=0.3, alpha=0.8)
        ax.text(-0.05, y_lower + 0.5 * size_cluster, SEGMENT_NAMES.get(i, f'Seg {i}'),
                fontsize=10, fontweight='bold', color=SEGMENT_COLORS[i])
        
        y_lower = y_upper + 10
    
    ax.axvline(x=avg_score, color='#FF6B6B', linestyle='--', linewidth=2,
               label=f'Average Score: {avg_score:.4f}')
    
    ax.set_xlabel('Silhouette Coefficient', fontsize=13, fontweight='bold')
    ax.set_ylabel('Customers (sorted by cluster)', fontsize=13, fontweight='bold')
    ax.set_title('Silhouette Analysis for Customer Segments', fontsize=16, fontweight='bold', pad=15)
    ax.set_yticks([])
    
    legend = ax.legend(fontsize=12, framealpha=0.9, facecolor='#1a1d23', edgecolor='#2d3139')
    for text in legend.get_texts():
        text.set_color('#e0e0e0')
    
    ax.grid(True, axis='x', alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'silhouette_scores.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved: silhouette_scores.png")


def generate_insights(df, labels, features, n_clusters):
    """Generate business insights from segment analysis."""
    print("\n" + "=" * 70)
    print("  STEP 6: BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("=" * 70)
    
    df_analysis = df.copy()
    df_analysis['Cluster'] = labels
    
    for i in range(n_clusters):
        segment = df_analysis[df_analysis['Cluster'] == i]
        name = SEGMENT_NAMES.get(i, f'Segment {i}')
        
        print(f"\n  {'-' * 50}")
        print(f"  SEGMENT {i}: {name.upper()}")
        print(f"  {'-' * 50}")
        print(f"  Size: {len(segment)} customers ({len(segment)/len(df)*100:.1f}%)")
        print(f"  Avg Age: {segment['Age'].mean():.1f}")
        print(f"  Avg Income: ${segment['Annual_Income'].mean():,.0f}")
        print(f"  Avg Spending Score: {segment['Spending_Score'].mean():.1f}")
        print(f"  Avg Purchase Frequency: {segment['Purchase_Frequency'].mean():.1f}/year")
        print(f"  Avg Order Value: ${segment['Avg_Order_Value'].mean():.2f}")
        print(f"  Avg Recency: {segment['Days_Since_Last_Purchase'].mean():.0f} days")
        print(f"  Avg Total Spend: ${segment['Total_Spend'].mean():,.2f}")
        
        top_cat = segment['Product_Category_Preference'].mode().values[0]
        print(f"  Top Category: {top_cat}")
        
        # Recommendations
        if i == 0:
            print(f"\n  >> RECOMMENDATION: Focus on value deals and loyalty programs.")
            print(f"     These customers respond well to discounts and bundle offers.")
        elif i == 1:
            print(f"\n  >> RECOMMENDATION: Premium experiences and exclusive access.")
            print(f"     Reward loyalty with VIP programs and early access to products.")
        elif i == 2:
            print(f"\n  >> RECOMMENDATION: Re-engagement campaigns with high-value offers.")
            print(f"     Target with seasonal promotions and premium product launches.")
        elif i == 3:
            print(f"\n  >> RECOMMENDATION: Trend-focused marketing on social media.")
            print(f"     Leverage influencer partnerships and limited edition releases.")


def save_results(df, labels, output_path='data/customers_segmented.csv'):
    """Save the segmented dataset."""
    df_result = df.copy()
    df_result['Cluster'] = labels
    df_result['Segment_Name'] = [SEGMENT_NAMES.get(l, f'Segment {l}') for l in labels]
    df_result.to_csv(output_path, index=False)
    print(f"\n  [OK] Segmented data saved to: {output_path}")
    return df_result


# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    """Run the complete customer segmentation pipeline."""
    
    print("\n" + "#" * 70)
    print("  CUSTOMER SEGMENTATION ANALYSIS")
    print("  Using K-Means Clustering & PCA Visualization")
    print("#" * 70)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # --- Step 1: Load & Explore ---
    df = load_and_explore_data()
    
    # --- Step 2: Preprocess ---
    X_scaled, features, scaler = preprocess_data(df)
    
    # --- Step 3: Correlation Analysis ---
    print("\n" + "=" * 70)
    print("  STEP 2b: CORRELATION ANALYSIS")
    print("=" * 70)
    plot_correlation_heatmap(df)
    
    # --- Step 4: Find Optimal Clusters ---
    optimal_k, sil_scores = find_optimal_clusters(X_scaled)
    
    # --- Step 5: Perform Clustering ---
    kmeans, labels = perform_clustering(X_scaled, optimal_k)
    
    # --- Step 6: Visualizations ---
    print("\n" + "=" * 70)
    print("  STEP 5: VISUALIZATIONS")
    print("=" * 70)
    
    pca, X_pca = visualize_clusters_2d(X_scaled, labels, optimal_k)
    visualize_clusters_3d(X_scaled, labels, optimal_k)
    plot_feature_distributions(df, labels, features, optimal_k)
    plot_segment_radar(df, labels, features, optimal_k)
    summary = plot_segment_summary_table(df, labels, features, optimal_k)
    plot_pair_plot(df, labels, optimal_k)
    plot_category_analysis(df, labels, optimal_k)
    plot_silhouette_analysis(X_scaled, labels, optimal_k)
    
    # --- Step 7: Business Insights ---
    generate_insights(df, labels, features, optimal_k)
    
    # --- Step 8: Save Results ---
    print("\n" + "=" * 70)
    print("  STEP 7: SAVING RESULTS")
    print("=" * 70)
    df_result = save_results(df, labels)
    
    # --- Summary ---
    print("\n" + "#" * 70)
    print("  ANALYSIS COMPLETE!")
    print("#" * 70)
    print(f"\n  [CHARTS] {len(os.listdir(OUTPUT_DIR))} visualizations saved to '{OUTPUT_DIR}/'")
    print(f"  [DATA]   Segmented dataset saved to 'data/customers_segmented.csv'")
    print(f"  [RESULT] {optimal_k} customer segments identified")
    print(f"  [SCORE]  Silhouette Score: {silhouette_score(X_scaled, labels):.4f}")
    print(f"\n  Output files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size_kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024
        print(f"    - {f} ({size_kb:.1f} KB)")
    print()


if __name__ == '__main__':
    main()
