import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scipy.cluster.hierarchy as sch
from sklearn.metrics import silhouette_score

# Paleta coerente com apresentacao.tex (ICMC/USP)
USP_BLUE = '#003366'
USP_DARK = '#001F3F'
USP_CYAN = '#008B99'
USP_GOLD = '#D49B00'
FOREST_GREEN = '#1B7A43'
ALERT_RED = '#B8292F'
SLATE_GRAY = '#4A5568'
LIGHT_BG = '#F4F7FA'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 0.9,
    'grid.color': '#E2E8F0',
    'grid.linestyle': '--',
    'grid.alpha': 0.75,
})

def fmt_pt(val, dec=2):
    return f"{val:.{dec}f}".replace('.', ',')


# ==============================================================================
# IDEIA 1: PREVIEW DA FIGURA 2D DE ATIVAÇÃO DOS FILTROS EM SÉRIE REAL (HOLDOUT)
# ==============================================================================
def generate_activation_preview(out_path='presentation/figures/preview_filter_activations.png'):
    c22 = np.load('results/canonical_22_filters.npy').squeeze(-1)
    # Série real do conjunto HOLDOUT-77 (nunca vista na descoberta dos filtros)
    df = pd.read_csv('sets/UCRArchive_2018/Coffee/Coffee_TEST.tsv', sep='\t', header=None)
    x = df.iloc[0, 1:].values.astype(float)
    x = (x - x.mean()) / (x.std() + 1e-8)
    t = np.arange(len(x))

    # 3 arquétipos complementares extraídos por K-Means Euclidiano (51 bases)
    specs = [
        (5,  'Arquétipo C5: Pico / Curvatura',    FOREST_GREEN, 0.35),
        (13, 'Arquétipo C13: Degrau Ascendente',  USP_GOLD,     0.35),
        (20, 'Arquétipo C20: Rampa Descendente',  USP_CYAN,     0.35),
    ]

    fig = plt.figure(figsize=(11.2, 5.4), facecolor='white')
    gs = gridspec.GridSpec(3, 2, width_ratios=[1.0, 4.1], hspace=0.44, wspace=0.14)

    for row, (idx, title, color, thresh_frac) in enumerate(specs):
        w = c22[idx]
        # Correlação cruzada 1D válida (sem artefato de zero-padding nas extremidades) + ReLU
        act_valid = np.correlate(x, w, mode='valid')
        relu_act = np.zeros_like(x)
        offset = len(w) // 2
        relu_act[offset:offset + len(act_valid)] = np.maximum(0.0, act_valid)
        act_norm = relu_act / (relu_act.max() + 1e-8)
        active_mask = act_norm >= thresh_frac

        # Coluna esquerda: forma do kernel congelado (L=8)
        ax_k = fig.add_subplot(gs[row, 0])
        k_idx = np.arange(len(w))
        ax_k.axhline(0, color='#CBD5E1', linewidth=0.9, zorder=1)
        ax_k.plot(k_idx, w, color=color, linewidth=2.2, marker='o', markersize=4.5,
                  markerfacecolor='white', markeredgewidth=1.8, zorder=3)
        ax_k.fill_between(k_idx, 0, w, color=color, alpha=0.14, zorder=2)
        ax_k.set_ylim(-2.0, 2.0)
        ax_k.set_xlim(-0.4, 7.4)
        ax_k.set_xticks([0, 2, 4, 6, 7])
        ax_k.set_yticks([-1, 0, 1])
        ax_k.tick_params(labelsize=7.5)
        ax_k.grid(True, alpha=0.5)
        ax_k.set_title(f"Kernel C{idx} (L=8)", fontsize=8.8, fontweight='bold', color=color, pad=4)
        if row == 2:
            ax_k.set_xlabel("Posição (k)", fontsize=8, color=SLATE_GRAY)
        ax_k.set_ylabel("Peso", fontsize=8, color=SLATE_GRAY)

        # Coluna direita: série real + destaque onde o filtro ativa
        ax_s = fig.add_subplot(gs[row, 1])
        for ti in range(len(t)):
            if active_mask[ti]:
                ax_s.axvspan(ti - 0.5, ti + 0.5, color=color, alpha=0.10 + 0.25 * act_norm[ti], lw=0, zorder=1)

        ax_s.plot(t, x, color=USP_BLUE, linewidth=1.55, alpha=0.90, label='Série Coffee (Holdout-77, z-norm)', zorder=2)
        ax_s.scatter(t[active_mask], x[active_mask], color=color, s=24, edgecolor='white',
                     linewidth=0.45, zorder=4, label=f'Ativação ReLU ≥ {int(thresh_frac*100)}% do pico')

        # Mini curva da resposta ReLU na base do eixo (escala secundária discreta)
        ax_r = ax_s.twinx()
        ax_r.fill_between(t, 0, relu_act, color=color, alpha=0.18, zorder=1)
        ax_r.plot(t, relu_act, color=color, linewidth=0.95, linestyle=':', alpha=0.80, zorder=2)
        ax_r.set_ylim(0, relu_act.max() * 3.2)
        ax_r.set_yticks([])
        for sp in ax_r.spines.values():
            sp.set_visible(False)

        ax_s.set_xlim(0, len(x) - 1)
        ax_s.set_ylim(x.min() - 0.55, x.max() + 0.65)
        ax_s.tick_params(labelsize=7.8)
        ax_s.grid(True, alpha=0.55)
        ax_s.set_title(
            f"{title}  (máx. ReLU = {fmt_pt(relu_act.max(), 2)}; {int(active_mask.sum())} instantes destacados)",
            fontsize=9.0, fontweight='bold', color=USP_DARK, loc='left', pad=4
        )
        if row == 0:
            ax_s.legend(loc='upper left', fontsize=7.6, frameon=True, framealpha=0.92, edgecolor='#CBD5E1')
        if row == 2:
            ax_s.set_xlabel("Instante temporal (t)", fontsize=8.3, color=SLATE_GRAY)
        ax_s.set_ylabel("Amplitude", fontsize=8, color=SLATE_GRAY)

    fig.suptitle(
        "Ativação Real de 3 Arquétipos Euclidianos em uma Série Inédita do Holdout (Coffee, T = 286)",
        fontsize=11.0, fontweight='bold', color=USP_BLUE, y=0.98
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.subplots_adjust(top=0.90, bottom=0.09, left=0.06, right=0.98)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {out_path}")


# ==============================================================================
# IDEIA 2: PROTÓTIPO 2D INTERATIVO OFFLINE DO DENDROGRAMA DE WARD (Q&A)
# ==============================================================================
def generate_dendrogram_explorer(out_path='presentation/dendrogram_explorer.html'):
    X_51 = np.load('results/extracted_filters_51_raw.npy')
    X_norm = (X_51 - X_51.mean(axis=1, keepdims=True)) / (X_51.std(axis=1, keepdims=True) + 1e-8)

    # Mesma amostra determinística do Slide 12 (N=2500, seed=42) para consistência exata (corte K=22 ≈ 17,3)
    rng = np.random.RandomState(42)
    sub_idx = rng.choice(len(X_norm), 2500, replace=False)
    X_sub = X_norm[sub_idx]
    Z = sch.linkage(X_sub, method='ward')

    P_LEAVES = 40
    ddata = sch.dendrogram(Z, truncate_mode='lastp', p=P_LEAVES, no_plot=True)

    # Extrair segmentos do dendrograma truncado (p=40 folhas => 39 merges)
    icoord = np.round(np.array(ddata['icoord']), 2).tolist()
    dcoord = np.round(np.array(ddata['dcoord']), 3).tolist()
    ivl = ddata['ivl']
    leaves_ids = ddata['leaves']  # IDs de nós na árvore Z (0..N-1 se folha original, >=N se nó interno)

    # Descobrir quais índices em X_sub pertencem a cada uma das 40 folhas truncadas
    n_samples = len(X_sub)
    node_members = {}

    def get_members(node_id):
        if node_id in node_members:
            return node_members[node_id]
        if node_id < n_samples:
            res = [int(node_id)]
        else:
            row = Z[node_id - n_samples]
            res = get_members(int(row[0])) + get_members(int(row[1]))
        node_members[node_id] = res
        return res

    leaf_members = [get_members(int(nid)) for nid in leaves_ids]
    leaf_counts = [len(m) for m in leaf_members]
    leaf_x = [5.0 + 10.0 * i for i in range(P_LEAVES)]

    # Pré-computar dados reais para cada K de 2 a 40
    k_states = {}
    metrics_curve = []

    for k in range(2, P_LEAVES + 1):
        d_low = float(Z[-k, 2])
        d_high = float(Z[-(k - 1), 2]) if k > 1 else d_low + 2.0
        cut_y = 0.5 * (d_low + d_high)

        labels = sch.fcluster(Z, t=k, criterion='maxclust')  # 1..k
        sil = float(silhouette_score(X_sub, labels, metric='euclidean'))

        # Mapear cada uma das 40 folhas truncadas ao seu cluster ID (1..k)
        # Como k <= P_LEAVES, todos os membros de uma folha truncada pertencem ao mesmo cluster!
        leaf_to_cluster = [int(labels[m[0]]) for m in leaf_members]

        clusters_info = []
        all_dists = []
        all_corrs = []

        # Calcular por cluster e ordenar por ordem da esquerda para direita no dendrograma
        # para manter correspondência visual limpa
        seen_order = []
        for cid in leaf_to_cluster:
            if cid not in seen_order:
                seen_order.append(cid)

        # Remapear IDs para 1..k na ordem esquerda->direita do dendrograma
        remap = {old_cid: new_idx + 1 for new_idx, old_cid in enumerate(seen_order)}
        leaf_to_cluster_ordered = [remap[c] for c in leaf_to_cluster]

        for old_cid in seen_order:
            new_cid = remap[old_cid]
            idx_c = np.where(labels == old_cid)[0]
            Xc = X_sub[idx_c]
            centroid = Xc.mean(axis=0)
            c_norm = (centroid - centroid.mean()) / (centroid.std() + 1e-8)

            dists = np.linalg.norm(Xc - centroid, axis=1)
            mean_dist = float(dists.mean())
            all_dists.extend(dists.tolist())

            # Correlação de Pearson de cada filtro com o centróide
            corrs = (Xc @ c_norm) / len(c_norm)
            mean_corr = float(corrs.mean())
            all_corrs.extend(corrs.tolist())

            # Selecionar até 16 membros determinísticos para desenhar o envelope de fundo
            sample_n = min(16, len(Xc))
            step = max(1, len(Xc) // sample_n)
            sample_members = np.round(Xc[::step][:sample_n], 2).tolist()

            clusters_info.append({
                'id': new_cid,
                'count': int(len(Xc)),
                'mean_dist': round(mean_dist, 2),
                'mean_corr': round(mean_corr, 2),
                'centroid': np.round(centroid, 3).tolist(),
                'members': sample_members,
            })

        overall_dist = float(np.mean(all_dists))
        overall_corr = float(np.mean(all_corrs))
        counts_list = [c['count'] for c in clusters_info]

        metrics_curve.append({
            'k': k,
            'cut_y': round(cut_y, 2),
            'sil': round(sil, 4),
            'dist': round(overall_dist, 3),
            'corr': round(overall_corr, 3),
        })

        k_states[str(k)] = {
            'k': k,
            'cut_y': round(cut_y, 2),
            'sil': round(sil, 4),
            'dist': round(overall_dist, 3),
            'corr': round(overall_corr, 3),
            'min_n': int(min(counts_list)),
            'max_n': int(max(counts_list)),
            'leaf_clusters': leaf_to_cluster_ordered,
            'clusters': clusters_info,
        }

    payload = {
        'n_total': int(len(X_norm)),
        'n_sample': int(n_samples),
        'p_leaves': P_LEAVES,
        'max_y': round(float(Z[-1, 2]) * 1.08, 2),
        'icoord': icoord,
        'dcoord': dcoord,
        'leaf_x': leaf_x,
        'leaf_counts': leaf_counts,
        'metrics_curve': metrics_curve,
        'states': k_states,
    }

    payload_json = json.dumps(payload, separators=(',', ':'))

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Explorador Hierárquico de Ward (Q&amp;A) - Filtros Fixos em Séries Temporais</title>
<style>
  :root {{
    --usp-blue: #003366;
    --usp-dark: #001F3F;
    --usp-cyan: #008B99;
    --usp-gold: #D49B00;
    --forest: #1B7A43;
    --alert: #B8292F;
    --slate: #4A5568;
    --bg: #F4F7FA;
    --card: #FFFFFF;
    --border: #D9E2EC;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: #1F2933;
  }}
  header {{
    background: var(--usp-dark);
    color: #fff;
    padding: 14px 24px;
    border-bottom: 4px solid var(--usp-cyan);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }}
  header h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }}
  header .sub {{
    font-size: 12px;
    color: #B8E1E8;
    margin-top: 3px;
  }}
  .badge {{
    background: rgba(0, 139, 153, 0.22);
    border: 1px solid var(--usp-cyan);
    color: #E0F7FA;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }}
  .container {{
    max-width: 1440px;
    margin: 0 auto;
    padding: 16px 20px 36px;
  }}
  .controls-bar {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    box-shadow: 0 2px 6px rgba(0, 31, 63, 0.05);
    margin-bottom: 14px;
  }}
  .slider-group {{
    display: flex;
    align-items: center;
    gap: 14px;
    flex: 1 1 360px;
  }}
  .slider-group label {{
    font-size: 13px;
    font-weight: 700;
    color: var(--usp-blue);
    white-space: nowrap;
  }}
  .slider-group input[type="range"] {{
    flex: 1;
    accent-color: var(--usp-blue);
    cursor: pointer;
    height: 6px;
  }}
  .k-pill-display {{
    background: var(--usp-blue);
    color: #fff;
    font-weight: 700;
    font-size: 15px;
    padding: 5px 12px;
    border-radius: 6px;
    min-width: 72px;
    text-align: center;
  }}
  .presets {{
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
  }}
  .preset-btn {{
    border: 1px solid var(--border);
    background: #F8FAFC;
    color: var(--usp-blue);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 11px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .preset-btn:hover {{
    background: #E6F0FA;
    border-color: var(--usp-blue);
  }}
  .preset-btn.active {{
    background: var(--usp-blue);
    color: #fff;
    border-color: var(--usp-blue);
  }}
  .preset-btn.highlight {{
    border-color: var(--forest);
    color: var(--forest);
  }}
  .preset-btn.highlight.active {{
    background: var(--forest);
    color: #fff;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--usp-blue);
    border-radius: 8px;
    padding: 10px 14px;
  }}
  .kpi.cyan {{ border-left-color: var(--usp-cyan); }}
  .kpi.green {{ border-left-color: var(--forest); }}
  .kpi.gold {{ border-left-color: var(--usp-gold); }}
  .kpi.red {{ border-left-color: var(--alert); }}
  .kpi .lbl {{
    font-size: 11px;
    color: var(--slate);
    text-transform: uppercase;
    letter-spacing: 0.4px;
    font-weight: 600;
  }}
  .kpi .val {{
    font-size: 20px;
    font-weight: 700;
    color: var(--usp-dark);
    margin-top: 2px;
  }}
  .kpi .hint {{
    font-size: 11px;
    color: #627D98;
    margin-top: 1px;
  }}
  .viz-grid {{
    display: grid;
    grid-template-columns: 2.35fr 1fr;
    gap: 14px;
    margin-bottom: 16px;
  }}
  @media (max-width: 1024px) {{
    .viz-grid {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    box-shadow: 0 2px 6px rgba(0, 31, 63, 0.04);
  }}
  .panel-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
    gap: 8px;
  }}
  .panel-header h2 {{
    margin: 0;
    font-size: 14px;
    color: var(--usp-blue);
  }}
  .panel-header span {{
    font-size: 11px;
    color: var(--slate);
  }}
  canvas {{
    display: block;
    width: 100%;
    border-radius: 6px;
  }}
  #dendroCanvas {{
    height: 310px;
    cursor: ns-resize;
    background: #FCFDFE;
    border: 1px solid #E6EEF5;
  }}
  #curveCanvas {{
    height: 310px;
    cursor: pointer;
    background: #FCFDFE;
    border: 1px solid #E6EEF5;
  }}
  .clusters-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 6px 0 10px;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .clusters-header h2 {{
    margin: 0;
    font-size: 15px;
    color: var(--usp-blue);
  }}
  .clusters-header .tip {{
    font-size: 12px;
    color: var(--slate);
  }}
  .cluster-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(156px, 1fr));
    gap: 10px;
  }}
  .c-card {{
    background: var(--card);
    border: 1.5px solid var(--border);
    border-radius: 8px;
    padding: 8px 9px 7px;
    transition: transform 0.12s ease, border-color 0.12s ease, box-shadow 0.12s ease;
    cursor: pointer;
  }}
  .c-card:hover, .c-card.active {{
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 51, 102, 0.14);
  }}
  .c-card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .c-card-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: var(--slate);
    margin-top: 3px;
  }}
  .c-canvas {{
    height: 76px;
    background: #FAFBFD;
    border: 1px solid #EDF2F7;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Explorador Interativo do Dendrograma de Ward (Apoio de Q&amp;A)</h1>
    <div class="sub">Filtros reais extraídos da 1ª camada (L = 8) em 51 bases de descoberta do UCR Archive (amostra determinística de 2.500 filtros idêntica ao Slide 12)</div>
  </div>
  <div class="badge">100% Offline &bull; Dados Reais (Fase 2 Euclidiana)</div>
</header>

<div class="container">
  <div class="controls-bar">
    <div class="slider-group">
      <label for="kSlider">Número de Clusters (K):</label>
      <input id="kSlider" type="range" min="2" max="40" value="22" step="1" />
      <div class="k-pill-display" id="kDisplay">K = 22</div>
    </div>
    <div class="presets">
      <button class="preset-btn" data-k="3">K = 3 (Macro-famílias)</button>
      <button class="preset-btn" data-k="8">K = 8</button>
      <button class="preset-btn" data-k="16">K = 16</button>
      <button class="preset-btn highlight" data-k="22">K = 22 (Proposta)</button>
      <button class="preset-btn" data-k="32">K = 32</button>
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi red">
      <div class="lbl">Corte (Distância Ward)</div>
      <div class="val" id="kpiCut">-</div>
      <div class="hint">Linha tracejada no dendrograma</div>
    </div>
    <div class="kpi green">
      <div class="lbl">Silhueta Euclidiana</div>
      <div class="val" id="kpiSil">-</div>
      <div class="hint">Coesão vs. separação (maior é melhor)</div>
    </div>
    <div class="kpi cyan">
      <div class="lbl">Correlação Pearson Média</div>
      <div class="val" id="kpiCorr">-</div>
      <div class="hint">Alinhamento filtro vs. centróide</div>
    </div>
    <div class="kpi gold">
      <div class="lbl">Dist. Intra-Cluster Média</div>
      <div class="val" id="kpiDist">-</div>
      <div class="hint">Dispersão euclidiana interna</div>
    </div>
    <div class="kpi">
      <div class="lbl">Tamanho dos Clusters</div>
      <div class="val" id="kpiRange">-</div>
      <div class="hint">Mínimo / Máximo (em 2.500 filtros)</div>
    </div>
  </div>

  <div class="viz-grid">
    <div class="panel">
      <div class="panel-header">
        <h2>Dendrograma de Ward (40 ramos principais)</h2>
        <span>Clique ou arraste verticalmente no gráfico para alterar a altura do corte</span>
      </div>
      <canvas id="dendroCanvas"></canvas>
    </div>
    <div class="panel">
      <div class="panel-header">
        <h2>Qualidade vs. K (K = 2 a 40)</h2>
        <span>Clique em qualquer K para saltar</span>
      </div>
      <canvas id="curveCanvas"></canvas>
    </div>
  </div>

  <div class="clusters-header">
    <h2 id="gridTitle">Arquétipos Resultantes para K = 22</h2>
    <div class="tip">Passe o mouse sobre um cartão para destacar o ramo correspondente no dendrograma acima.</div>
  </div>
  <div class="cluster-grid" id="clusterGrid"></div>
</div>

<script>
const DATA = {payload_json};

// Paleta distinta e sóbria para diferenciar clusters vizinhos
const PALETTE = [
  '#003366', '#008B99', '#1B7A43', '#D49B00', '#B8292F',
  '#5A4FCF', '#C05621', '#2B6CB0', '#2F855A', '#9B2C2C',
  '#0D9488', '#B7791F', '#434190', '#97266D', '#2C7A7B'
];

function clusterColor(cid) {{
  return PALETTE[(cid - 1) % PALETTE.length];
}}

function fmtPT(num, dec = 2) {{
  return Number(num).toFixed(dec).replace('.', ',');
}}

let currentK = 22;
let hoveredCluster = null;
let isDraggingDendro = false;

const kSlider = document.getElementById('kSlider');
const kDisplay = document.getElementById('kDisplay');
const dendroCanvas = document.getElementById('dendroCanvas');
const curveCanvas = document.getElementById('curveCanvas');
const clusterGrid = document.getElementById('clusterGrid');

function setupHiDPI(canvas) {{
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {{ ctx, w: rect.width, h: rect.height }};
}}

function drawDendrogram() {{
  const {{ ctx, w, h }} = setupHiDPI(dendroCanvas);
  const st = DATA.states[String(currentK)];
  const pad = {{ l: 48, r: 16, t: 18, b: 30 }};
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;

  const maxX = DATA.p_leaves * 10;
  const maxY = DATA.max_y;
  const sx = x => pad.l + (x / maxX) * plotW;
  const sy = y => pad.t + plotH - (y / maxY) * plotH;

  ctx.clearRect(0, 0, w, h);

  // Grade horizontal
  ctx.strokeStyle = '#E6EEF5';
  ctx.lineWidth = 1;
  ctx.font = '10.5px sans-serif';
  ctx.fillStyle = '#4A5568';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const yStep = 10;
  for (let yv = 0; yv <= maxY; yv += yStep) {{
    const py = sy(yv);
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
    ctx.fillText(String(yv), pad.l - 7, py);
  }}

  // Rótulo eixo Y
  ctx.save();
  ctx.translate(14, pad.t + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.font = 'bold 11px sans-serif';
  ctx.fillStyle = '#003366';
  ctx.fillText('Distância Ward', 0, 0);
  ctx.restore();

  // Destaque de faixa vertical para o cluster sob o mouse
  if (hoveredCluster !== null) {{
    const xs = [];
    for (let i = 0; i < DATA.p_leaves; i++) {{
      if (st.leaf_clusters[i] === hoveredCluster) xs.push(DATA.leaf_x[i]);
    }}
    if (xs.length > 0) {{
      const x1 = sx(Math.min(...xs) - 4.5);
      const x2 = sx(Math.max(...xs) + 4.5);
      ctx.fillStyle = clusterColor(hoveredCluster) + '22';
      ctx.fillRect(x1, pad.t, x2 - x1, plotH);
    }}
  }}

  // Função auxiliar: qual cluster domina uma coordenada x de folha
  function clusterAtX(xVal) {{
    const leafIdx = Math.max(0, Math.min(DATA.p_leaves - 1, Math.round((xVal - 5) / 10)));
    return st.leaf_clusters[leafIdx];
  }}

  // Desenhar ramos do dendrograma
  for (let i = 0; i < DATA.icoord.length; i++) {{
    const ic = DATA.icoord[i];
    const dc = DATA.dcoord[i];
    const topY = dc[1];
    const isBelowCut = topY <= st.cut_y;

    let strokeCol = '#94A3B8';
    let lw = 1.45;
    if (isBelowCut) {{
      const cid = clusterAtX(0.5 * (ic[0] + ic[3]));
      strokeCol = clusterColor(cid);
      lw = (hoveredCluster === cid) ? 3.2 : 1.9;
      if (hoveredCluster !== null && hoveredCluster !== cid) {{
        strokeCol = strokeCol + '44';
      }}
    }}

    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(sx(ic[0]), sy(dc[0]));
    ctx.lineTo(sx(ic[1]), sy(dc[1]));
    ctx.lineTo(sx(ic[2]), sy(dc[2]));
    ctx.lineTo(sx(ic[3]), sy(dc[3]));
    ctx.stroke();
  }}

  // Marcadores de folhas na base
  for (let i = 0; i < DATA.p_leaves; i++) {{
    const cid = st.leaf_clusters[i];
    const px = sx(DATA.leaf_x[i]);
    const py = sy(0);
    ctx.fillStyle = clusterColor(cid);
    ctx.beginPath();
    ctx.arc(px, py + 5, (hoveredCluster === cid) ? 4.2 : 2.6, 0, Math.PI * 2);
    ctx.fill();
  }}

  // Legenda eixo X
  ctx.fillStyle = '#4A5568';
  ctx.font = '10.5px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('40 folhas truncadas (cada ponto colorido indica o cluster atribuído ao ramo no corte atual)', pad.l + plotW / 2, h - 8);

  // Linha de corte horizontal interativa
  const cutPy = sy(st.cut_y);
  ctx.save();
  ctx.strokeStyle = '#B8292F';
  ctx.lineWidth = 2.2;
  ctx.setLineDash([7, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, cutPy);
  ctx.lineTo(w - pad.r, cutPy);
  ctx.stroke();
  ctx.restore();

  // Etiqueta da linha de corte
  const labelText = `Corte K = ${{currentK}}  (d = ${{fmtPT(st.cut_y, 1)}})`;
  ctx.font = 'bold 11px sans-serif';
  const tw = ctx.measureText(labelText).width + 14;
  const bx = w - pad.r - tw - 4;
  const by = Math.max(pad.t + 2, cutPy - 22);
  ctx.fillStyle = '#B8292F';
  ctx.beginPath();
  ctx.roundRect(bx, by, tw, 18, 4);
  ctx.fill();
  ctx.fillStyle = '#fff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(labelText, bx + tw / 2, by + 9.5);
}}

function drawMetricsCurve() {{
  const {{ ctx, w, h }} = setupHiDPI(curveCanvas);
  const pad = {{ l: 44, r: 44, t: 24, b: 32 }};
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;

  const curve = DATA.metrics_curve;
  const minK = 2, maxK = DATA.p_leaves;
  const sx = k => pad.l + ((k - minK) / (maxK - minK)) * plotW;

  const sils = curve.map(d => d.sil);
  const corrs = curve.map(d => d.corr);
  const silMin = 0.0, silMax = Math.max(0.25, Math.ceil(Math.max(...sils) * 20) / 20);
  const corrMin = 0.35, corrMax = 0.90;

  const sySil = v => pad.t + plotH - ((v - silMin) / (silMax - silMin)) * plotH;
  const syCorr = v => pad.t + plotH - ((v - corrMin) / (corrMax - corrMin)) * plotH;

  ctx.clearRect(0, 0, w, h);

  // Grade leve
  ctx.strokeStyle = '#E6EEF5';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {{
    const py = pad.t + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
  }}

  // Referência fixa em K=22
  const x22 = sx(22);
  ctx.save();
  ctx.strokeStyle = '#D49B00';
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(x22, pad.t);
  ctx.lineTo(x22, pad.t + plotH);
  ctx.stroke();
  ctx.restore();

  // Marcador vertical do K atual
  const xCur = sx(currentK);
  ctx.strokeStyle = '#B8292F';
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(xCur, pad.t);
  ctx.lineTo(xCur, pad.t + plotH);
  ctx.stroke();

  // Curva Correlação Pearson Média (eixo direito, ciano)
  ctx.strokeStyle = '#008B99';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  curve.forEach((d, idx) => {{
    const px = sx(d.k), py = syCorr(d.corr);
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.stroke();

  // Curva Silhueta Euclidiana (eixo esquerdo, verde)
  ctx.strokeStyle = '#1B7A43';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  curve.forEach((d, idx) => {{
    const px = sx(d.k), py = sySil(d.sil);
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.stroke();

  // Pontos no K atual
  const curD = curve[currentK - minK];
  ctx.fillStyle = '#1B7A43';
  ctx.beginPath(); ctx.arc(xCur, sySil(curD.sil), 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#008B99';
  ctx.beginPath(); ctx.arc(xCur, syCorr(curD.corr), 4.5, 0, Math.PI * 2); ctx.fill();

  // Eixos Y (esquerdo Silhueta, direito Correlação)
  ctx.font = '10px sans-serif';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {{
    const py = pad.t + (plotH * i) / 4;
    const sv = silMax - (silMax - silMin) * (i / 4);
    const cv = corrMax - (corrMax - corrMin) * (i / 4);
    ctx.fillStyle = '#1B7A43';
    ctx.textAlign = 'right';
    ctx.fillText(fmtPT(sv, 2), pad.l - 5, py);
    ctx.fillStyle = '#008B99';
    ctx.textAlign = 'left';
    ctx.fillText(fmtPT(cv, 2), w - pad.r + 5, py);
  }}

  // Eixo X
  ctx.fillStyle = '#4A5568';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  [2, 8, 16, 22, 32, 40].forEach(kv => {{
    ctx.fillText(String(kv), sx(kv), pad.t + plotH + 6);
  }});
  ctx.font = 'bold 10.5px sans-serif';
  ctx.fillText('Número de clusters (K)', pad.l + plotW / 2, h - 12);

  // Legenda topo
  ctx.font = 'bold 10.5px sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#1B7A43';
  ctx.fillText('● Silhueta (esq.)', pad.l, 11);
  ctx.fillStyle = '#008B99';
  ctx.fillText('● Corr. Pearson (dir.)', pad.l + 96, 11);
  ctx.fillStyle = '#D49B00';
  ctx.textAlign = 'right';
  ctx.fillText('┆ K=22', w - pad.r, 11);
}}

function drawSparkline(canvas, cluster, color) {{
  const {{ ctx, w, h }} = setupHiDPI(canvas);
  const pad = {{ l: 8, r: 8, t: 8, b: 8 }};
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const minY = -2.4, maxY = 2.4;

  const sx = i => pad.l + (i / 7) * plotW;
  const sy = v => pad.t + plotH - ((Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * plotH;

  ctx.clearRect(0, 0, w, h);

  // Linha zero
  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, sy(0));
  ctx.lineTo(w - pad.r, sy(0));
  ctx.stroke();

  // Membros reais ao fundo
  ctx.strokeStyle = 'rgba(74, 85, 104, 0.22)';
  ctx.lineWidth = 1;
  cluster.members.forEach(m => {{
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {{
      const px = sx(i), py = sy(m[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();
  }});

  // Centróide real em destaque
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.3;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {{
    const px = sx(i), py = sy(cluster.centroid[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.stroke();

  // Pontos do centróide
  ctx.fillStyle = '#fff';
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  for (let i = 0; i < 8; i++) {{
    ctx.beginPath();
    ctx.arc(sx(i), sy(cluster.centroid[i]), 2.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }}
}}

function renderClusterCards() {{
  const st = DATA.states[String(currentK)];
  document.getElementById('gridTitle').textContent =
    `Arquétipos Resultantes para K = ${{currentK}} (ordenados da esquerda para a direita no dendrograma)`;

  clusterGrid.innerHTML = '';
  st.clusters.forEach(cl => {{
    const col = clusterColor(cl.id);
    const card = document.createElement('div');
    card.className = 'c-card';
    card.style.borderTop = `3px solid ${{col}}`;
    card.innerHTML = `
      <div class="c-card-head" style="color:${{col}}">
        <span>Cluster C${{cl.id}}</span>
        <span>n = ${{cl.count}}</span>
      </div>
      <canvas class="c-canvas"></canvas>
      <div class="c-card-meta">
        <span>r = ${{fmtPT(cl.mean_corr, 2)}}</span>
        <span>d = ${{fmtPT(cl.mean_dist, 2)}}</span>
      </div>
    `;
    card.addEventListener('mouseenter', () => {{
      hoveredCluster = cl.id;
      card.style.borderColor = col;
      drawDendrogram();
    }});
    card.addEventListener('mouseleave', () => {{
      hoveredCluster = null;
      card.style.borderColor = 'var(--border)';
      drawDendrogram();
    }});
    clusterGrid.appendChild(card);
    const cvs = card.querySelector('canvas');
    requestAnimationFrame(() => drawSparkline(cvs, cl, col));
  }});
}}

function updateView(k) {{
  currentK = Math.max(2, Math.min(DATA.p_leaves, Math.round(k)));
  const st = DATA.states[String(currentK)];

  kSlider.value = currentK;
  kDisplay.textContent = `K = ${{currentK}}`;

  document.getElementById('kpiCut').textContent = fmtPT(st.cut_y, 2);
  document.getElementById('kpiSil').textContent = fmtPT(st.sil, 3);
  document.getElementById('kpiCorr').textContent = fmtPT(st.corr, 3);
  document.getElementById('kpiDist').textContent = fmtPT(st.dist, 2);
  document.getElementById('kpiRange').textContent = `${{st.min_n}} / ${{st.max_n}}`;

  document.querySelectorAll('.preset-btn').forEach(btn => {{
    btn.classList.toggle('active', Number(btn.dataset.k) === currentK);
  }});

  drawDendrogram();
  drawMetricsCurve();
  renderClusterCards();
}}

// Interação direta no dendrograma (arrastar ou clicar para definir altura de corte)
function setKFromDendroEvent(e) {{
  const rect = dendroCanvas.getBoundingClientRect();
  const y = e.clientY - rect.top;
  const padT = 18, padB = 30;
  const plotH = rect.height - padT - padB;
  const frac = Math.max(0, Math.min(1, 1 - (y - padT) / plotH));
  const targetY = frac * DATA.max_y;

  // Encontrar o K cujo cut_y está mais próximo de targetY
  let bestK = currentK, bestDiff = Infinity;
  for (let k = 2; k <= DATA.p_leaves; k++) {{
    const diff = Math.abs(DATA.states[String(k)].cut_y - targetY);
    if (diff < bestDiff) {{
      bestDiff = diff;
      bestK = k;
    }}
  }}
  if (bestK !== currentK) updateView(bestK);
}}

dendroCanvas.addEventListener('mousedown', e => {{
  isDraggingDendro = true;
  setKFromDendroEvent(e);
}});
window.addEventListener('mousemove', e => {{
  if (isDraggingDendro) setKFromDendroEvent(e);
}});
window.addEventListener('mouseup', () => {{ isDraggingDendro = false; }});

// Clique direto no gráfico de métricas
curveCanvas.addEventListener('click', e => {{
  const rect = curveCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const padL = 44, padR = 44;
  const frac = Math.max(0, Math.min(1, (x - padL) / (rect.width - padL - padR)));
  const k = Math.round(2 + frac * (DATA.p_leaves - 2));
  updateView(k);
}});

kSlider.addEventListener('input', e => updateView(Number(e.target.value)));
document.querySelectorAll('.preset-btn').forEach(btn => {{
  btn.addEventListener('click', () => updateView(Number(btn.dataset.k)));
}});

window.addEventListener('resize', () => {{
  drawDendrogram();
  drawMetricsCurve();
  renderClusterCards();
}});

updateView(22);
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Saved {out_path} ({size_kb:.1f} KB) | K=22 cut_y={k_states['22']['cut_y']} sil={k_states['22']['sil']} corr={k_states['22']['corr']}")


if __name__ == '__main__':
    generate_activation_preview()
    generate_dendrogram_explorer()
