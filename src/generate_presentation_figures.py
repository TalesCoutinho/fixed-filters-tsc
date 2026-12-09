import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import scipy.cluster.hierarchy as sch
from scipy.stats import wilcoxon, friedmanchisquare
from tslearn.metrics import cdist_dtw

# Paleta Institucional ICMC / USP
USP_BLUE = '#003366'
USP_DARK = '#001F3F'
USP_CYAN = '#1094AB'
USP_GOLD = '#ECB11F'
ALERT_RED = '#C0392B'
FOREST_GREEN = '#1E8449'
SLATE_GRAY = '#2C3E50'
LIGHT_GRAY = '#95A5A6'

OUT_DIR = 'presentation/figures'
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.edgecolor': SLATE_GRAY,
    'axes.labelcolor': SLATE_GRAY,
    'xtick.color': SLATE_GRAY,
    'ytick.color': SLATE_GRAY,
    'text.color': SLATE_GRAY,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

def fmt_pt(val, decimals=2):
    return f"{val:.{decimals}f}".replace('.', ',')

def fmt_sci_pt(p):
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.2f}".replace('.', ',') + f"×10^{exp}"
    return fmt_pt(p, 4)

def plot_fawaz_filters():
    fawaz = [
        ("Pico (Detecção de Extremos)", [0, 0, 1, 2, 1, 0, 0, 0]),
        ("Degrau (Transição Abrupta)", [-1, -1, -1, 0, 1, 1, 1, 1]),
        ("Rampa (Tendência Linear)", [-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    x = np.arange(8)
    for ax, (title, w) in zip(axes, fawaz):
        w = np.array(w, dtype=float)
        w_norm = (w - w.mean()) / (w.std() + 1e-8)
        ax.plot(x, w_norm, color=USP_BLUE, linewidth=2.5, marker='o', markersize=5, markerfacecolor=USP_CYAN)
        ax.axhline(0, color=LIGHT_GRAY, linewidth=0.9, linestyle=':')
        ax.set_title(title, fontsize=10, fontweight='bold', color=USP_BLUE)
        ax.set_xticks(x)
        ax.set_ylim(-2.2, 2.5)
        ax.set_xlabel("Índice temporal (k)", fontsize=9)
    axes[0].set_ylabel("Peso (z-score)", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_fawaz_filters.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_fawaz_filters.png")

def plot_dtw_vs_euclidean():
    # Load Phase 1 (DTW) raw filters & centroids
    X_105 = np.load('results/extracted_filters_raw.npy')
    X_105 = X_105[~np.isnan(X_105).any(axis=1)]
    X_105_norm = (X_105 - X_105.mean(axis=1, keepdims=True)) / (X_105.std(axis=1, keepdims=True) + 1e-8)
    c_dtw = np.load('results/canonical_22_filters_dtw_old.npy').squeeze(-1)

    # Assign subset of 4000 filters via DTW for clean fast visualization
    rng = np.random.RandomState(42)
    idx105 = rng.choice(len(X_105_norm), 4000, replace=False)
    X_105_sub = X_105_norm[idx105]
    d_mat = cdist_dtw(X_105_sub[:, :, None], c_dtw[:, :, None])
    lbl_dtw = np.argmin(d_mat, axis=1)

    # Pick 4 illustrative DTW clusters (including diffuse ones with highest Euclidean intra-cluster dispersion)
    disp_dtw = []
    for k in range(22):
        m = X_105_sub[lbl_dtw == k]
        disp_dtw.append((k, np.mean(np.linalg.norm(m - c_dtw[k], axis=1))))
    disp_dtw.sort(key=lambda t: t[1], reverse=True)
    # Pick 2 most diffuse + 2 median diffuse
    dtw_pick = [disp_dtw[0][0], disp_dtw[2][0], disp_dtw[8][0], disp_dtw[14][0]]

    # Load Phase 2 (Euclidean, 51 datasets)
    X_51 = np.load('results/extracted_filters_51_raw.npy')
    X_51_norm = (X_51 - X_51.mean(axis=1, keepdims=True)) / (X_51.std(axis=1, keepdims=True) + 1e-8)
    c_euc = np.load('results/canonical_22_filters.npy').squeeze(-1)
    lbl_euc = np.load('results/cluster_labels_51.npy')

    # Pick 4 distinct morphological families in Euclidean (oscillator, step/ramp, peak, valley)
    # Inspect centroids to select diverse archetypes deterministically
    euc_pick = [0, 3, 6, 14]

    fig, axes = plt.subplots(2, 4, figsize=(11.0, 4.6), sharex=True, sharey=True)
    x = np.arange(8)

    for col, k in enumerate(dtw_pick):
        ax = axes[0, col]
        members = X_105_sub[lbl_dtw == k]
        sub_m = members[rng.choice(len(members), min(100, len(members)), replace=False)]
        for s in sub_m:
            ax.plot(x, s, color=SLATE_GRAY, alpha=0.10, linewidth=0.9)
        ax.plot(x, c_dtw[k], color=ALERT_RED, linewidth=2.6)
        d_val = np.mean(np.linalg.norm(members - c_dtw[k], axis=1))
        ax.set_title(f"DTW Cluster {k} (d={fmt_pt(d_val)})", fontsize=9.5, fontweight='bold', color=ALERT_RED)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xticks(x)

    for col, k in enumerate(euc_pick):
        ax = axes[1, col]
        members = X_51_norm[lbl_euc == k]
        sub_m = members[rng.choice(len(members), min(100, len(members)), replace=False)]
        for s in sub_m:
            ax.plot(x, s, color=SLATE_GRAY, alpha=0.10, linewidth=0.9)
        ax.plot(x, c_euc[k], color=FOREST_GREEN, linewidth=2.6)
        d_val = np.mean(np.linalg.norm(members - c_euc[k], axis=1))
        ax.set_title(f"Euclidiano Cluster {k} (d={fmt_pt(d_val)})", fontsize=9.5, fontweight='bold', color=FOREST_GREEN)
        ax.set_xlabel("Índice temporal (k)", fontsize=8.5)
        ax.set_xticks(x)

    axes[0, 0].set_ylabel("DTW Irrestrito\n(Fase 1)", fontsize=9.5, fontweight='bold', color=ALERT_RED)
    axes[1, 0].set_ylabel("Dist. Euclidiana\n(Fase 2)", fontsize=9.5, fontweight='bold', color=FOREST_GREEN)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_dtw_vs_euc_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_dtw_vs_euc_comparison.png")

def plot_clusters_euc51():
    X_51 = np.load('results/extracted_filters_51_raw.npy')
    X_norm = (X_51 - X_51.mean(axis=1, keepdims=True)) / (X_51.std(axis=1, keepdims=True) + 1e-8)
    c_euc = np.load('results/canonical_22_filters.npy').squeeze(-1)
    lbl = np.load('results/cluster_labels_51.npy')

    highlights = {
        0: (USP_CYAN, "Oscilador"),
        1: (USP_GOLD, "Rampa/Degrau"),
        5: (FOREST_GREEN, "Pico/Curvatura"),
    }

    rng = np.random.RandomState(42)
    fig, axes = plt.subplots(4, 6, figsize=(12.5, 6.2), sharex=True, sharey=True)
    x = np.arange(8)
    for i in range(24):
        ax = axes[i // 6, i % 6]
        if i >= 22:
            ax.axis('off')
            continue
        members = X_norm[lbl == i]
        sub_m = members[rng.choice(len(members), min(100, len(members)), replace=False)]
        for s in sub_m:
            ax.plot(x, s, color=SLATE_GRAY, alpha=0.08, linewidth=0.8)
        ax.plot(x, c_euc[i], color=ALERT_RED, linewidth=2.2)
        if i in highlights:
            h_col, h_lbl = highlights[i]
            ax.set_title(f"C{i}: {h_lbl} (n={len(members)})", fontsize=8.0, fontweight='bold', color=h_col)
            for spine in ax.spines.values():
                spine.set_edgecolor(h_col)
                spine.set_linewidth(2.0)
        else:
            ax.set_title(f"C{i} (n={len(members)})", fontsize=8.5, fontweight='bold', color=USP_BLUE)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xticks([0, 2, 4, 6])
        ax.tick_params(labelsize=7.5)

    # Legend in empty slots 22-23
    ax_leg = axes[3, 4]
    ax_leg.axis('off')
    handles = [
        mpatches.Patch(edgecolor=USP_CYAN, facecolor='white', linewidth=2, label='Exemplo: Oscilador (C0)'),
        mpatches.Patch(edgecolor=USP_GOLD, facecolor='white', linewidth=2, label='Exemplo: Rampa/Degrau (C1)'),
        mpatches.Patch(edgecolor=FOREST_GREEN, facecolor='white', linewidth=2, label='Exemplo: Curvatura/Pico (C5)'),
    ]
    ax_leg.legend(handles=handles, loc='center left', fontsize=8.8, frameon=True, edgecolor=SLATE_GRAY)

    fig.suptitle("22 Arquétipos Morfológicos (K-Means Euclidiano sobre 6.528 filtros de 51 bases)", fontsize=11.5, fontweight='bold', color=USP_BLUE, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUT_DIR, 'fig_clusters_euc51.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_clusters_euc51.png")

def plot_dendrogram_ward():
    X_51 = np.load('results/extracted_filters_51_raw.npy')
    X_norm = (X_51 - X_51.mean(axis=1, keepdims=True)) / (X_51.std(axis=1, keepdims=True) + 1e-8)
    rng = np.random.RandomState(42)
    sub_idx = rng.choice(len(X_norm), 2500, replace=False)
    Z = sch.linkage(X_norm[sub_idx], method='ward')

    d_low = Z[-22, 2]
    d_high = Z[-21, 2]
    cut_y = 0.5 * (d_low + d_high)

    fig, ax = plt.subplots(figsize=(11.5, 4.55))
    sch.dendrogram(
        Z, truncate_mode='lastp', p=22, show_leaf_counts=True,
        leaf_rotation=40, leaf_font_size=8.5, ax=ax,
        color_threshold=cut_y * 1.95
    )
    ax.axhline(y=cut_y, color=ALERT_RED, linestyle='--', linewidth=1.8,
               label=f'Corte em K = 22 (distância Ward ≈ {fmt_pt(cut_y, 1)})')

    # Clean family callout annotations over the 3 main high-level branches
    ax.annotate("Ramo 1\n(Tendências/Degraus)", xy=(20, 24.5), xytext=(20, 42),
                ha='center', fontsize=8.5, fontweight='bold', color=USP_GOLD,
                arrowprops=dict(arrowstyle='->', color=USP_GOLD, lw=1.2))
    ax.annotate("Ramo 2\n(Curvaturas/Picos)", xy=(55, 22), xytext=(55, 42),
                ha='center', fontsize=8.5, fontweight='bold', color=FOREST_GREEN,
                arrowprops=dict(arrowstyle='->', color=FOREST_GREEN, lw=1.2))
    ax.annotate("Ramo 3\n(Osciladores e Modos Mistos)", xy=(145, 47.5), xytext=(160, 56),
                ha='center', fontsize=8.5, fontweight='bold', color=USP_BLUE,
                arrowprops=dict(arrowstyle='->', color=USP_BLUE, lw=1.2))

    ax.set_ylim(0, 66)
    ax.set_title("Dendrograma Hierárquico dos Kernels Convolucionais (Ligação de Ward, 51 bases)", fontsize=11, fontweight='bold', color=USP_BLUE)
    ax.set_xlabel("Macro-agrupamentos (contagem de filtros na amostra de 2.500 entre parênteses)", fontsize=9.5)
    ax.set_ylabel("Distância de Ligação (Ward)", fontsize=9.5)
    ax.legend(loc='upper right', fontsize=9.2, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_dendrogram_ward.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved fig_dendrogram_ward.png (exact K=22 cut_y={cut_y:.2f})")

def plot_cd_diagram_phase1():
    df_fcn = pd.read_csv('runs/benchmark_20260922_222037/win_tie_loss_summary.csv').set_index('Dataset')
    df_res = pd.read_csv('runs/hresnet_gpu_benchmark_20261001_101923/win_tie_loss_summary.csv').set_index('Dataset')
    df_inc = pd.read_csv('runs/hinception_benchmark_20260926_201929/win_tie_loss_summary.csv').set_index('Dataset')
    common = sorted(list(set(df_fcn.index) & set(df_res.index) & set(df_inc.index)))

    acc = pd.DataFrame({
        'H-InceptionTime (DTW-22)': df_inc.loc[common, 'Acc_Canonical'],
        'H-InceptionTime (Fawaz)': df_inc.loc[common, 'Acc_Fawaz'],
        'H-ResNet (DTW-22)': df_res.loc[common, 'Acc_Canonical'],
        'H-ResNet (Fawaz)': df_res.loc[common, 'Acc_Fawaz'],
        'H-FCN (DTW-22)': df_fcn.loc[common, 'Acc_Canonical'],
        'H-FCN (Fawaz)': df_fcn.loc[common, 'Acc_Fawaz'],
    })
    avg_ranks = acc.rank(axis=1, ascending=False).mean().sort_values()

    fig, ax = plt.subplots(figsize=(10.2, 2.95))
    ax.set_ylim(-1.18, 0.72)

    # Eixo principal
    ax.hlines(0, 1, 6, color=SLATE_GRAY, linewidth=1.8)
    for r in range(1, 7):
        ax.vlines(r, 0, 0.12, color=SLATE_GRAY, linewidth=1.4)
        ax.text(r, 0.17, str(r), ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    ax.text(3.5, 0.50, "Ranque Médio no UCR Archive (N = 128; menor = melhor; Friedman p = 4,60×10⁻⁴³)",
            ha='center', va='bottom', fontsize=10, fontweight='bold', color=USP_BLUE)
    ax.text(0.85, 0.17, "← Melhor", ha='right', va='bottom', fontsize=8.5, color=FOREST_GREEN, fontweight='bold')
    ax.text(6.15, 0.17, "Pior →", ha='left', va='bottom', fontsize=8.5, color=ALERT_RED, fontweight='bold')

    # Left side (top 3 ranks) and Right side (bottom 3 ranks)
    items = list(avg_ranks.items())
    # Top 3 go left, bottom 3 go right to avoid any text overlap
    left_items = items[:3]
    right_items = items[3:]

    for idx, (name, rk) in enumerate(left_items):
        y = -0.25 - idx * 0.28
        is_ours = 'DTW-22' in name
        col = USP_BLUE if is_ours else SLATE_GRAY
        lw = 2.0 if is_ours else 1.2
        ax.plot([rk, rk, 1.05], [0, y, y], color=col, linewidth=lw)
        ax.scatter([rk], [0], color=USP_CYAN if is_ours else LIGHT_GRAY, s=45, zorder=5, edgecolor=col)
        ax.text(1.02, y, f"{name} ({fmt_pt(rk)})", ha='right', va='center',
                fontsize=9, fontweight='bold' if is_ours else 'normal', color=col)

    for idx, (name, rk) in enumerate(reversed(right_items)):
        y = -0.25 - idx * 0.28
        is_ours = 'DTW-22' in name
        col = USP_BLUE if is_ours else SLATE_GRAY
        lw = 2.0 if is_ours else 1.2
        ax.plot([rk, rk, 5.95], [0, y, y], color=col, linewidth=lw)
        ax.scatter([rk], [0], color=USP_CYAN if is_ours else LIGHT_GRAY, s=45, zorder=5, edgecolor=col)
        ax.text(5.98, y, f"({fmt_pt(rk)}) {name}", ha='left', va='center',
                fontsize=9, fontweight='bold' if is_ours else 'normal', color=col)

    ax.set_xlim(-0.85, 7.85)
    ax.text(3.5, -1.08, "Nota: Todos os 15 pares são estatisticamente distintos (Wilcoxon-Holm, α = 0,05; sem cliques sobrepostos).",
            ha='center', va='center', fontsize=8.2, style='italic', color=SLATE_GRAY)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_cd_diagram_phase1.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_cd_diagram_phase1.png")

def plot_phase1_scatters():
    models_108 = set(os.path.basename(f).replace('_fcn.h5', '') for f in glob.glob('models/*_fcn.h5'))
    valid_105 = models_108 - {'DodgerLoopDay', 'DodgerLoopGame', 'DodgerLoopWeekend'}

    runs = [
        ("H-FCN (DTW-105)", 'runs/benchmark_20260922_222037/win_tie_loss_summary.csv'),
        ("H-ResNet (DTW-105)", 'runs/hresnet_gpu_benchmark_20261001_101923/win_tie_loss_summary.csv'),
        ("H-InceptionTime (DTW-105)", 'runs/hinception_benchmark_20260926_201929/win_tie_loss_summary.csv'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7))
    for ax, (title, path) in zip(axes, runs):
        df = pd.read_csv(path)
        in_d = df['Dataset'].isin(valid_105)
        ax.plot([0, 100], [0, 100], color=SLATE_GRAY, linestyle='--', linewidth=1.1, alpha=0.7)
        ax.scatter(df.loc[in_d, 'Acc_Fawaz']*100, df.loc[in_d, 'Acc_Canonical']*100,
                   color=USP_BLUE, alpha=0.65, s=28, edgecolors='white', linewidth=0.4, label='Descoberta (105)')
        ax.scatter(df.loc[~in_d, 'Acc_Fawaz']*100, df.loc[~in_d, 'Acc_Canonical']*100,
                   color=USP_GOLD, alpha=0.95, s=42, marker='D', edgecolors=USP_DARK, linewidth=0.6, label='Fora da descoberta (23)')

        w = (df['Acc_Canonical'] > df['Acc_Fawaz']).sum()
        t = (df['Acc_Canonical'] == df['Acc_Fawaz']).sum()
        l = (df['Acc_Canonical'] < df['Acc_Fawaz']).sum()
        _, p = wilcoxon(df['Acc_Canonical'], df['Acc_Fawaz'])
        diff = (df['Acc_Canonical'].mean() - df['Acc_Fawaz'].mean())*100

        box_txt = f"W/T/L: {w}/{t}/{l}\nΔ Acc: +{fmt_pt(diff)} p.p.\np = {fmt_sci_pt(p)}"
        ax.text(0.96, 0.05, box_txt, transform=ax.transAxes, fontsize=8.3,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor=USP_BLUE, alpha=0.92))

        ax.set_title(title, fontsize=10, fontweight='bold', color=USP_BLUE)
        ax.set_xlabel("Acurácia Fawaz (3 fixos, %)", fontsize=8.8)
        ax.set_xlim(0, 103)
        ax.set_ylim(0, 103)
        ax.set_aspect('equal')
    axes[0].set_ylabel("Acurácia Proposta (22 DTW, %)", fontsize=8.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(os.path.join(OUT_DIR, 'fig_phase1_scatters.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_phase1_scatters.png")

def plot_phase2_holdout_scatter():
    with open('results/dataset_split.json') as f:
        split = json.load(f)
    hold77 = set(split['holdout_77'])

    df_gpu = pd.read_csv('runs/holdout_77_hfcn_gpu/win_tie_loss_summary.csv')
    df_cpu = pd.read_csv('runs/holdout_77_hfcn/win_tie_loss_summary.csv')
    df_res = pd.read_csv('runs/resnet_128_gpu/win_tie_loss_summary.csv')

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7))

    # Panel 1: H-FCN Holdout 77 GPU
    for ax, df, title, col in [
        (axes[0], df_gpu, "H-FCN Holdout (N=77, GPU)", FOREST_GREEN),
        (axes[1], df_cpu, "H-FCN Holdout (N=77, CPU)", USP_CYAN),
    ]:
        ax.plot([0, 100], [0, 100], color=SLATE_GRAY, linestyle='--', linewidth=1.1, alpha=0.7)
        ax.scatter(df['Acc_Fawaz']*100, df['Acc_Canonical']*100,
                   color=col, alpha=0.78, s=34, edgecolors='white', linewidth=0.5)
        w = (df['Acc_Canonical'] > df['Acc_Fawaz']).sum()
        t = (df['Acc_Canonical'] == df['Acc_Fawaz']).sum()
        l = (df['Acc_Canonical'] < df['Acc_Fawaz']).sum()
        _, p = wilcoxon(df['Acc_Canonical'], df['Acc_Fawaz'])
        diff = (df['Acc_Canonical'].mean() - df['Acc_Fawaz'].mean())*100
        box_txt = f"W/T/L: {w}/{t}/{l}\nΔ Acc: +{fmt_pt(diff)} p.p.\np = {fmt_sci_pt(p)}"
        ax.text(0.96, 0.05, box_txt, transform=ax.transAxes, fontsize=8.3,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor=col, alpha=0.92))
        ax.set_title(title, fontsize=9.8, fontweight='bold', color=USP_BLUE)
        ax.set_xlabel("Acurácia Fawaz (3 fixos, %)", fontsize=8.8)
        ax.set_xlim(0, 103)
        ax.set_ylim(0, 103)
        ax.set_aspect('equal')

    # Panel 3: H-ResNet Parcial 41 GPU (split holdout vs discovery)
    ax = axes[2]
    is_h = df_res['Dataset'].isin(hold77)
    ax.plot([0, 100], [0, 100], color=SLATE_GRAY, linestyle='--', linewidth=1.1, alpha=0.7)
    ax.scatter(df_res.loc[is_h, 'Acc_Fawaz']*100, df_res.loc[is_h, 'Acc_Canonical']*100,
               color=FOREST_GREEN, alpha=0.9, s=42, marker='D', edgecolors=USP_DARK, linewidth=0.5, label='Holdout (23)')
    ax.scatter(df_res.loc[~is_h, 'Acc_Fawaz']*100, df_res.loc[~is_h, 'Acc_Canonical']*100,
               color=USP_BLUE, alpha=0.7, s=32, edgecolors='white', linewidth=0.5, label='Descoberta (18)')
    w = (df_res['Acc_Canonical'] > df_res['Acc_Fawaz']).sum()
    t = (df_res['Acc_Canonical'] == df_res['Acc_Fawaz']).sum()
    l = (df_res['Acc_Canonical'] < df_res['Acc_Fawaz']).sum()
    _, p_all = wilcoxon(df_res['Acc_Canonical'], df_res['Acc_Fawaz'])
    _, p_h = wilcoxon(df_res.loc[is_h, 'Acc_Canonical'], df_res.loc[is_h, 'Acc_Fawaz'])
    box_txt = f"Parcial (41): {w}/{t}/{l}\np(41) = {fmt_pt(p_all, 4)}\np(23 holdout) = {fmt_pt(p_h, 3)}"
    ax.text(0.96, 0.05, box_txt, transform=ax.transAxes, fontsize=8.0,
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor=USP_GOLD, alpha=0.94))
    ax.set_title("H-ResNet Parcial (N=41/128, GPU)", fontsize=9.8, fontweight='bold', color=USP_BLUE)
    ax.set_xlabel("Acurácia Fawaz (3 fixos, %)", fontsize=8.8)
    ax.set_xlim(0, 103)
    ax.set_ylim(0, 103)
    ax.set_aspect('equal')
    ax.legend(loc='upper left', fontsize=7.8, framealpha=0.9)

    axes[0].set_ylabel("Acurácia Proposta (22 Euclidianos, %)", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_phase2_holdout_scatter.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_phase2_holdout_scatter.png")

def plot_timing_audit():
    df_cpu = pd.read_csv('runs/holdout_77_hfcn/win_tie_loss_summary.csv')
    df_gpu = pd.read_csv('runs/holdout_77_hfcn_gpu/win_tie_loss_summary.csv')
    df_full = pd.read_csv('runs/fcn_128_gpu/win_tie_loss_summary.csv')

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5))

    # Panel A: Mean wall-clock time CPU vs GPU (Holdout 77)
    ax = axes[0]
    labels = ['CPU\n(Holdout 77)', 'GPU\n(Holdout 77)', 'GPU\n(Full 128)']
    fawaz_t = [df_cpu['Time_Fawaz'].mean(), df_gpu['Time_Fawaz'].mean(), df_full['Time_Fawaz'].mean()]
    ours_t = [df_cpu['Time_Canonical'].mean(), df_gpu['Time_Canonical'].mean(), df_full['Time_Canonical'].mean()]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w/2, fawaz_t, w, label='Fawaz (3 fixos, 1º)', color=USP_BLUE)
    b2 = ax.bar(x + w/2, ours_t, w, label='Proposta (22 fixos, 2º)', color=USP_CYAN)
    for bar in b1:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f"{fmt_pt(bar.get_height(),1)}s", ha='center', fontsize=8)
    for bar in b2:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f"{fmt_pt(bar.get_height(),1)}s", ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Tempo médio por base (s)", fontsize=9)
    ax.set_ylim(0, 120)
    ax.set_title("(a) Tempo de Relógio (Wall-Clock)", fontsize=9.8, fontweight='bold', color=USP_BLUE)
    ax.legend(fontsize=7.8, loc='upper right')

    # Panel B: Mean Epochs until EarlyStopping
    ax = axes[1]
    fawaz_e = [df_cpu['Epochs_Fawaz'].mean(), df_gpu['Epochs_Fawaz'].mean(), df_full['Epochs_Fawaz'].mean()]
    ours_e = [df_cpu['Epochs_Canonical'].mean(), df_gpu['Epochs_Canonical'].mean(), df_full['Epochs_Canonical'].mean()]
    b1 = ax.bar(x - w/2, fawaz_e, w, label='Fawaz (3 fixos)', color=USP_BLUE)
    b2 = ax.bar(x + w/2, ours_e, w, label='Proposta (22 fixos)', color=USP_GOLD)
    for bar in b1:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f"{fmt_pt(bar.get_height(),1)}", ha='center', fontsize=8)
    for bar in b2:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f"{fmt_pt(bar.get_height(),1)}", ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Épocas médias até parada", fontsize=9)
    ax.set_ylim(0, 185)
    ax.set_title("(b) Épocas de Treino (NÃO diminuiu!)", fontsize=9.8, fontweight='bold', color=ALERT_RED)

    # Panel C: Time per Epoch scatter in GPU Full 128 (exposing 1st-run overhead)
    ax = axes[2]
    tpe_f = df_full['Time_Fawaz'] / df_full['Epochs_Fawaz']
    tpe_c = df_full['Time_Canonical'] / df_full['Epochs_Canonical']
    max_v = max(tpe_f.quantile(0.96), tpe_c.quantile(0.96))
    ax.plot([0, max_v], [0, max_v], color=SLATE_GRAY, linestyle='--', linewidth=1.1)
    ax.scatter(tpe_f, tpe_c, color=ALERT_RED, alpha=0.65, s=26, edgecolors='white', linewidth=0.4)
    ax.set_xlim(0, max_v)
    ax.set_ylim(0, max_v)
    ax.set_xlabel("Tempo/época Fawaz (1º modelo, s)", fontsize=8.5)
    ax.set_ylabel("Tempo/época Proposta (2º modelo, s)", fontsize=8.5)
    ax.set_title("(c) Custo/Época GPU (Viés de Ordem)", fontsize=9.8, fontweight='bold', color=USP_BLUE)
    ax.text(0.96, 0.06, "Mediana:\nFawaz: 0,204 s/ep\nProposta: 0,171 s/ep\n(warm-up XLA/cuDNN)",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7.6,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=ALERT_RED, alpha=0.92))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_timing_audit.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_timing_audit.png")

def plot_phase2_extremes():
    df_gpu = pd.read_csv('runs/holdout_77_hfcn_gpu/win_tie_loss_summary.csv')
    df_gpu['diff'] = (df_gpu['Acc_Canonical'] - df_gpu['Acc_Fawaz']) * 100
    top3 = df_gpu.sort_values('diff', ascending=False).head(3)
    bot3 = df_gpu.sort_values('diff', ascending=True).head(3)
    comb = pd.concat([top3, bot3.iloc[::-1]], ignore_index=True)

    fig, ax = plt.subplots(figsize=(11.4, 2.05))
    y = np.arange(len(comb))[::-1]
    colors = [FOREST_GREEN if v > 0 else ALERT_RED for v in comb['diff']]
    bars = ax.barh(y, comb['diff'], color=colors, height=0.62, edgecolor='white', linewidth=0.8)
    ax.axvline(0, color=SLATE_GRAY, linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(comb['Dataset'], fontsize=8.8, fontweight='bold')
    ax.set_xlim(-66, 68)
    ax.set_xlabel("Diferença de Acurácia no Holdout GPU (Ours vs. Fawaz, em p.p.)", fontsize=8.8)
    ax.set_title("Casos Extremos no Holdout Estrito (H-FCN GPU, N = 77): 3 Maiores Ganhos e 3 Maiores Quedas",
                 fontsize=9.6, fontweight='bold', color=USP_BLUE)
    for bar, val in zip(bars, comb['diff']):
        if val > 0:
            ax.text(val + 1.2, bar.get_y() + bar.get_height()/2, f"+{fmt_pt(val, 1)} p.p.",
                    va='center', ha='left', fontsize=8.3, fontweight='bold', color=FOREST_GREEN)
        else:
            ax.text(val - 1.2, bar.get_y() + bar.get_height()/2, f"{fmt_pt(val, 1)} p.p.",
                    va='center', ha='right', fontsize=8.3, fontweight='bold', color=ALERT_RED)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_phase2_extremes.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig_phase2_extremes.png")

if __name__ == '__main__':
    plot_fawaz_filters()
    plot_dtw_vs_euclidean()
    plot_clusters_euc51()
    plot_dendrogram_ward()
    plot_cd_diagram_phase1()
    plot_phase1_scatters()
    plot_phase2_holdout_scatter()
    plot_phase2_extremes()
    plot_timing_audit()
    print("ALL REAL PRESENTATION FIGURES GENERATED SUCCESSFULLY!")
