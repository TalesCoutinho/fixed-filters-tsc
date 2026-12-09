import os
import sys
import gpu_setup
import time
import json
import argparse
import pandas as pd
import numpy as np
import tensorflow as tf

physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for gpu in physical_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

from sklearn.metrics import classification_report, confusion_matrix
from data_loader import load_ucr_dataset

from hresnet_model import build_h_resnet

def save_detailed_metrics(model, history, X_test, y_test, classes, model_name, dataset_dir):
    """
    Extrai e salva as métricas detalhadas de avaliação.
    """
    hist_file = os.path.join(dataset_dir, f"history_{model_name}.json")
    with open(hist_file, 'w') as f:
        json.dump(history.history, f, indent=4)
        
    y_pred_probs = model.predict(X_test, batch_size=16, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    target_names = [str(c) for c in classes]
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    rep_file = os.path.join(dataset_dir, f"classification_report_{model_name}.json")
    with open(rep_file, 'w') as f:
        json.dump(report, f, indent=4)
        
    cm = confusion_matrix(y_test, y_pred)
    cm_file = os.path.join(dataset_dir, f"confusion_matrix_{model_name}.npy")
    np.save(cm_file, cm)
    
    return report['macro avg']['f1-score']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=str, default='runs/resnet_128_gpu', help='Diretório para salvar os logs deste run.')
    parser.add_argument('--split', type=str, default='all', choices=['all', 'holdout', 'discovery'], help='Split de datasets para avaliar')
    args = parser.parse_args()
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)
    
    results_file = os.path.join(run_dir, "win_tie_loss_summary.csv")
    
    if os.path.exists(results_file):
        df_results = pd.read_csv(results_file)
        completed_datasets = df_results['Dataset'].tolist()
    else:
        columns = [
            'Dataset', 
            'Acc_Fawaz', 'F1_Fawaz', 'Epochs_Fawaz', 'Time_Fawaz', 'Params_Fawaz',
            'Acc_Canonical', 'F1_Canonical', 'Epochs_Canonical', 'Time_Canonical', 'Params_Canonical'
        ]
        df_results = pd.DataFrame(columns=columns)
        completed_datasets = []
        df_results.to_csv(results_file, index=False)

    # Identificando datasets com base no split selecionado
    if os.path.exists('results/dataset_split.json') and args.split in ['holdout', 'discovery']:
        with open('results/dataset_split.json') as f:
            split_data = json.load(f)
        if args.split == 'holdout':
            all_datasets = split_data['holdout_77']
        else:
            all_datasets = split_data['discovery_51']
    elif os.path.exists('sets/UCRArchive_2018'):
        all_datasets = [f for f in os.listdir('sets/UCRArchive_2018') if os.path.isdir(os.path.join('sets/UCRArchive_2018', f))]
    elif os.path.exists('models'):
        all_datasets = [f.replace('_fcn.h5', '') for f in os.listdir('models') if f.endswith('_fcn.h5')]
    else:
        all_datasets = ["SonyAIBORobotSurface1", "Chinatown"]

    all_datasets.sort()
    print(f"Total de Datasets para Avaliar com H-ResNet (Split={args.split}): {len(all_datasets)}")
    
    try:
        canonical_filters = np.load('results/canonical_22_filters.npy')
    except:
        print("ERRO: 'results/canonical_22_filters.npy' não encontrado.")
        return
        
    fawaz_filters = np.array([
        [0, 0, 1, 2, 1, 0, 0, 0],       
        [-1, -1, -1, 0, 1, 1, 1, 1],    
        [-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5] 
    ])

    for i, ds in enumerate(all_datasets):
        if ds in completed_datasets:
            continue
            
        print(f"\n[{i+1}/{len(all_datasets)}] Avaliando {ds}...")
        X_train, y_train, X_test, y_test, classes = load_ucr_dataset(ds)
        if X_train is None:
            continue
            
        dataset_dir = os.path.join(run_dir, "datasets", ds)
        os.makedirs(dataset_dir, exist_ok=True)
            
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = len(classes)
        
        # EarlyStopping com patience = 40 (menos que os 50 da InceptionTime)
        early_stop = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=40, restore_best_weights=True)
        
        # 1. H-ResNet Fawaz (3 filtros fixos)
        print("  -> Treinando H-ResNet (Fawaz)...")
        model_fawaz = build_h_resnet(input_shape, num_classes, fawaz_filters)
        params_fawaz = model_fawaz.count_params()
        
        start_time = time.time()
        history_fawaz = model_fawaz.fit(X_train, y_train, epochs=200, batch_size=16, verbose=0, callbacks=[early_stop])
        time_fawaz = time.time() - start_time
        epochs_fawaz = len(history_fawaz.history['loss'])
        
        acc_fawaz = model_fawaz.evaluate(X_test, y_test, batch_size=16, verbose=0)[1]
        f1_fawaz = save_detailed_metrics(model_fawaz, history_fawaz, X_test, y_test, classes, "Fawaz", dataset_dir)
        
        # 2. H-ResNet Canonical (22 filtros fixos)
        print("  -> Treinando H-ResNet (Canônicos)...")
        model_canon = build_h_resnet(input_shape, num_classes, canonical_filters)
        params_canon = model_canon.count_params()
        
        start_time = time.time()
        history_canon = model_canon.fit(X_train, y_train, epochs=200, batch_size=16, verbose=0, callbacks=[early_stop])
        time_canon = time.time() - start_time
        epochs_canon = len(history_canon.history['loss'])
        
        acc_canon = model_canon.evaluate(X_test, y_test, batch_size=16, verbose=0)[1]
        f1_canon = save_detailed_metrics(model_canon, history_canon, X_test, y_test, classes, "Canonical", dataset_dir)
        
        print(f"  Acurácia -> Fawaz: {acc_fawaz:.4f} | Canônico: {acc_canon:.4f}")
        print(f"  F1-Score -> Fawaz: {f1_fawaz:.4f} | Canônico: {f1_canon:.4f}")
        print(f"  Velocidade -> Fawaz: {epochs_fawaz} ep ({time_fawaz:.1f}s) | Canônico: {epochs_canon} ep ({time_canon:.1f}s)")
        
        new_row = pd.DataFrame([{
            'Dataset': ds, 
            'Acc_Fawaz': acc_fawaz, 'F1_Fawaz': f1_fawaz, 'Epochs_Fawaz': epochs_fawaz, 'Time_Fawaz': time_fawaz, 'Params_Fawaz': params_fawaz,
            'Acc_Canonical': acc_canon, 'F1_Canonical': f1_canon, 'Epochs_Canonical': epochs_canon, 'Time_Canonical': time_canon, 'Params_Canonical': params_canon
        }])
        new_row.to_csv(results_file, mode='a', header=False, index=False)
        
    print("\n" + "="*50)
    print("AVALIAÇÃO H-RESNET COMPLETA E À PROVA DE BALAS!")
    print(f"Os logs de cada dataset e a tabela mestre estão em: {run_dir}")
    print("="*50)

if __name__ == "__main__":
    main()
