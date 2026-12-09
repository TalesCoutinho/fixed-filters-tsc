import os
import sys
import gpu_setup
import time
import json
import argparse
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import load_ucr_dataset

def build_hfcn(input_shape, num_classes, fixed_filters, num_trainable_first_layer=64):
    """
    Constrói a arquitetura H-FCN conforme descrita no paper de Fawaz.
    Bloco 1: Filtros Fixos + `num_trainable_first_layer` treináveis.
    Bloco 2: 128 treináveis
    Bloco 3: 64 treináveis
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            
    inputs = tf.keras.layers.Input(shape=input_shape)
    
    kernel_size = 8
    num_fixed = fixed_filters.shape[0]
    total_filters = num_fixed + num_trainable_first_layer
    
    # Injetar os pesos fixos no modelo
    fixed_weights = np.zeros((kernel_size, 1, num_fixed))
    for i in range(num_fixed):
        fixed_weights[:, 0, i] = np.ravel(fixed_filters[i])
        
    # Camada Fixa
    conv1_fixed_layer = tf.keras.layers.Conv1D(filters=num_fixed, kernel_size=kernel_size, padding='same', use_bias=False, trainable=False)
    conv1_fixed = conv1_fixed_layer(inputs)
    conv1_fixed_layer.set_weights([fixed_weights])
    
    # Camada Treinável
    conv1_trainable_layer = tf.keras.layers.Conv1D(filters=num_trainable_first_layer, kernel_size=kernel_size, padding='same', use_bias=False)
    conv1_trainable = conv1_trainable_layer(inputs)
    
    # Concatenar as saídas (Eixo dos Canais)
    concat_out = tf.keras.layers.Concatenate(axis=-1)([conv1_fixed, conv1_trainable])
    
    # Batch Norm + ReLU do Bloco 1
    x = tf.keras.layers.BatchNormalization()(concat_out)
    x = tf.keras.layers.Activation('relu')(x)
    
    # Bloco 2
    x = tf.keras.layers.Conv1D(filters=128, kernel_size=5, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    
    # Bloco 3
    x = tf.keras.layers.Conv1D(filters=64, kernel_size=3, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    
    # Global Average Pooling + Dense Classifier
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model

def save_detailed_metrics(model, history, X_test, y_test, classes, model_name, dataset_dir):
    """
    Extrai e salva as métricas detalhadas de avaliação.
    """
    # 1. Salvar History (Loss/Acc por época)
    hist_file = os.path.join(dataset_dir, f"history_{model_name}.json")
    with open(hist_file, 'w') as f:
        json.dump(history.history, f, indent=4)
        
    # 2. Gerar Predições
    y_pred_probs = model.predict(X_test, batch_size=16, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # 3. Salvar Classification Report (F1-score, Precision, Recall)
    # Lida com classes potencialmente não preditas (zero_division)
    target_names = [str(c) for c in classes]
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    rep_file = os.path.join(dataset_dir, f"classification_report_{model_name}.json")
    with open(rep_file, 'w') as f:
        json.dump(report, f, indent=4)
        
    # 4. Salvar Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_file = os.path.join(dataset_dir, f"confusion_matrix_{model_name}.npy")
    np.save(cm_file, cm)
    
    # Retorna o macro avg f1-score para acompanhamento
    return report['macro avg']['f1-score']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=str, default='runs/holdout_77_hfcn', help='Diretório para salvar os logs deste run.')
    parser.add_argument('--split', type=str, default='holdout', choices=['all', 'holdout', 'discovery'], help='Split de datasets para avaliar')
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
        all_datasets = ["SonyAIBORobotSurface1", "Chinatown"] # Fallback

    all_datasets.sort()
    print(f"Modo de Avaliação: Split={args.split} | Total de Datasets para Avaliar: {len(all_datasets)}")
    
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
            
        # Criar a pasta do dataset dentro do run_dir
        dataset_dir = os.path.join(run_dir, "datasets", ds)
        os.makedirs(dataset_dir, exist_ok=True)
            
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = len(classes)
        
        early_stop = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)
        
        # 1. H-FCN Fawaz (3 filtros fixos)
        print("  -> Treinando H-FCN (Fawaz)...")
        model_fawaz = build_hfcn(input_shape, num_classes, fawaz_filters)
        params_fawaz = model_fawaz.count_params()
        
        start_time = time.time()
        history_fawaz = model_fawaz.fit(X_train, y_train, epochs=200, batch_size=16, verbose=0, callbacks=[early_stop])
        time_fawaz = time.time() - start_time
        epochs_fawaz = len(history_fawaz.history['loss'])
        
        acc_fawaz = model_fawaz.evaluate(X_test, y_test, batch_size=16, verbose=0)[1]
        f1_fawaz = save_detailed_metrics(model_fawaz, history_fawaz, X_test, y_test, classes, "Fawaz", dataset_dir)
        
        # 2. H-FCN Canonical (22 filtros fixos)
        print("  -> Treinando H-FCN (Canônicos)...")
        model_canon = build_hfcn(input_shape, num_classes, canonical_filters)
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
        
        # Salva o resultado progressivamente
        new_row = pd.DataFrame([{
            'Dataset': ds, 
            'Acc_Fawaz': acc_fawaz, 'F1_Fawaz': f1_fawaz, 'Epochs_Fawaz': epochs_fawaz, 'Time_Fawaz': time_fawaz, 'Params_Fawaz': params_fawaz,
            'Acc_Canonical': acc_canon, 'F1_Canonical': f1_canon, 'Epochs_Canonical': epochs_canon, 'Time_Canonical': time_canon, 'Params_Canonical': params_canon
        }])
        new_row.to_csv(results_file, mode='a', header=False, index=False)
        
    print("\n" + "="*50)
    print("AVALIAÇÃO COMPLETA E À PROVA DE BALAS!")
    print(f"Os logs de cada dataset e a tabela mestre estão em: {run_dir}")
    print("="*50)

if __name__ == "__main__":
    main()
