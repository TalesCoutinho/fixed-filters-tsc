# Filtros Convolucionais Fixos Orientados a Dados para Classificação de Séries Temporais

Repositório público do trabalho prático desenvolvido na disciplina **Aprendizado de Máquina para Séries Temporais** (Departamento de Ciências de Computação, ICMC-USP, Prof. Dr. Diego Furtado Silva), por **Tales Coutinho Moreira**.

O projeto investiga a descoberta não supervisionada de 22 arquétipos convolucionais unidimensionais ($L=8$) a partir dos pesos aprendidos na primeira camada de *Fully Convolutional Networks* (FCNs) treinadas em bases do *UCR Time Series Classification Archive*, comparando sua injeção congelada em arquiteturas híbridas (H-FCN, H-ResNet e H-InceptionTime) contra um *baseline* simplificado de 3 filtros manuais ($L=8$) inspirado em Ismail-Fawaz et al. (2022).

---

## Estrutura do Repositório

```text
.
├── src/
│   ├── gpu_setup.py                       # Pré-carregamento CUDA/cuDNN para TensorFlow em Linux
│   ├── data_loader.py                     # Carregador UCR Archive (.tsv offline ou download via aeon)
│   ├── fcn_model.py                       # FCN padrão (128/256/128) para colheita de filtros
│   ├── train.py                           # Treinamento das FCNs base nas bases de descoberta
│   ├── extract.py                         # Extração dos kernels conv1 (L=8)
│   ├── cluster_euclidean_51.py            # Fase 2: K-Means Euclidiano (K=22) sobre 51 bases (6.528 filtros)
│   ├── hfcn_benchmark.py                  # Benchmark H-FCN (3+64=67 vs. 22+64=86 canais)
│   ├── hresnet_model.py                   # Definição H-ResNet (3+64=67 vs. 22+64=86 canais)
│   ├── hresnet_benchmark.py               # Benchmark H-ResNet
│   ├── hinception_model.py                # Definição H-InceptionTime (3+32=35 vs. 22+32=54 canais)
│   ├── hinception_benchmark.py            # Benchmark H-InceptionTime
│   ├── generate_presentation_figures.py   # Geração das figuras oficiais a partir dos CSVs reais
│   └── generate_preview_visuals.py        # Geração da figura de ativações (Coffee) e explorador Ward HTML
├── results/
│   ├── dataset_split.json                 # Partição determinística estrita: 51 descoberta / 77 holdout (seed 42)
│   ├── extracted_filters_51_raw.npy       # 6.528 filtros conv1 válidos extraídos das 51 bases
│   ├── canonical_22_filters.npy           # 22 centróides euclidianos finais (Fase 2)
│   └── canonical_22_filters_dtw_old.npy   # 22 centróides DTW irrestritos (Fase 1, arquivamento)
├── runs/                                  # Tabelas consolidadas (win_tie_loss_summary.csv) de todos os experimentos
├── report/                                # Relatório em LaTeX no padrão oficial ICMC (packages/icmc) + PDF
├── presentation/                          # Slides LaTeX Beamer Metropolis + PDF + dendrogram_explorer.html
└── requirements.txt
```

---

## Reprodução Rápida

### 1. Ambiente Python

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduzir Agrupamento Euclidiano (Fase 2), Figuras e Explorador Interativo

Não é necessário baixar os 128 datasets do UCR para reproduzir a clusterização da Fase 2 nem as figuras dos resultados auditados, pois os filtros extraídos (`results/extracted_filters_51_raw.npy`) e os resumos de todos os experimentos (`runs/*/win_tie_loss_summary.csv`) estão versionados neste repositório:

```bash
python src/cluster_euclidean_51.py
python src/generate_presentation_figures.py
```

Para abrir o explorador interativo offline do Dendrograma de Ward (apoio de Q&A):

```bash
xdg-open presentation/dendrogram_explorer.html
```

### 3. Reproduzir Benchmarks de Treinamento (H-FCN, H-ResNet, H-InceptionTime)

O carregador `src/data_loader.py` lê o UCR Archive 2018 localmente em `sets/UCRArchive_2018/<Dataset>/<Dataset>_{TRAIN,TEST}.tsv` ou realiza download automático via `aeon`.

```bash
# H-FCN no holdout estrito de 77 bases inéditas (Fase 2, zero data leakage)
python src/hfcn_benchmark.py --run-dir runs/my_holdout_77_hfcn --split holdout

# H-FCN em todas as 128 bases
python src/hfcn_benchmark.py --run-dir runs/my_fcn_128 --split all

# H-ResNet no holdout estrito de 77 bases
python src/hresnet_benchmark.py --run-dir runs/my_holdout_77_resnet --split holdout
```

---

## Resumo dos Resultados Auditados

| Fase / Experimento | $N$ | Baseline (3 fixos) | Proposta (22 fixos) | $\Delta$ Acurácia | W / T / L | $p$-valor (Wilcoxon) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fase 1 (DTW-105) H-FCN | 128 | 60,63% | **65,69%** | +5,06 p.p. | 75 / 13 / 40 | $9{,}24 \times 10^{-5}$ |
| Fase 1 (DTW-105) H-ResNet | 128 | 68,55% | **71,68%** | +3,13 p.p. | 65 / 13 / 50 | $3{,}79 \times 10^{-2}$ |
| Fase 1 (DTW-105) H-InceptionTime | 128 | 74,63% | **78,46%** | +3,83 p.p. | 69 / 16 / 43 | $1{,}52 \times 10^{-3}$ |
| **Fase 2 (Euclidiana-51) H-FCN Holdout GPU** | **77** | **60,15%** | **65,88%** | **+5,73 p.p.** | **52 / 7 / 18** | **$6{,}03 \times 10^{-5}$** |
| Fase 2 (Euclidiana-51) H-FCN Holdout CPU | 77 | 60,62% | **67,94%** | +7,33 p.p. | 53 / 7 / 17 | $2{,}97 \times 10^{-5}$ |
| Fase 2 (Euclidiana-51) H-FCN Completo GPU | 128 | 59,79% | **66,17%** | +6,38 p.p. | 81 / 12 / 35 | $3{,}40 \times 10^{-6}$ |
| Fase 2 (Euclidiana-51) H-ResNet Parcial GPU | 41 (23 holdout) | 64,85% | 70,27% | +5,43 p.p. (+2,51 holdout) | 28 / 2 / 11 | 0,0060 (0,3065 holdout) |

---

## Compilação dos Documentos LaTeX

```bash
# Relatório (padrão oficial ICMC / abnTeX2)
cd report
pdflatex -interaction=nonstopmode trabalho_series_temporais.tex
bibtex trabalho_series_temporais
pdflatex -interaction=nonstopmode trabalho_series_temporais.tex
pdflatex -interaction=nonstopmode trabalho_series_temporais.tex

# Apresentação (Beamer Metropolis)
cd ../presentation
pdflatex -interaction=nonstopmode apresentacao.tex
pdflatex -interaction=nonstopmode apresentacao.tex
```

## Agradecimentos

Os experimentos utilizam o *UCR Time Series Classification Archive* (Dau et al., 2019). Agradecemos a Eamonn Keogh, Hoang Anh Dau, Anthony Bagnall e colaboradores pela disponibilização pública do repositório.
