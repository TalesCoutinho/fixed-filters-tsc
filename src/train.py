import os
import sys
import tensorflow as tf
from data_loader import load_ucr_dataset
from fcn_model import build_fcn
from aeon.datasets.tsc_datasets import univariate, univariate_variable_length

# Parâmetros oficiais do artigo
EPOCHS = 2000

def get_all_ucr_names():
    # Retorna os 112 univariate equal length + 16 univariate variable length = 128 datasets
    return list(univariate) + list(univariate_variable_length)

def train_dataset(dataset_name):
    print(f"--- Treinando FCN no dataset: {dataset_name} ---")
    X_train, y_train, X_test, y_test, classes = load_ucr_dataset(dataset_name)
    if X_train is None:
        print(f"Pulando {dataset_name} devido a erro no download ou carregamento.")
        return
        
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = len(classes)
    
    # Cálculo do batch_size conforme o paper: min(16, N_train / 10)
    batch_size = max(1, min(16, len(X_train) // 10))
    print(f"Amostras de treino: {len(X_train)} | Batch Size calculado: {batch_size}")
    
    # Construção do modelo
    model = build_fcn(input_shape, num_classes)
    
    # Callbacks (Paciência de 50 para interromper se a rede já convergiu e economizar tempo)
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)
    
    # Treinamento
    model.fit(X_train, y_train, 
              epochs=EPOCHS, 
              batch_size=batch_size, 
              validation_data=(X_test, y_test),
              callbacks=[early_stopping],
              verbose=2) # verbose=2 é mais limpo para logs grandes
              
    # Salvando modelo
    model_path = os.path.join("models", f"{dataset_name}_fcn.h5")
    model.save(model_path)
    print(f"Modelo salvo para {dataset_name} em {model_path}\n")

def train_all(datasets):
    os.makedirs("models", exist_ok=True)
    for idx, d in enumerate(datasets):
        print(f"[{idx+1}/{len(datasets)}] Processando...")
        
        # Ignorar se o modelo já existe (retomada automática em caso de queda de luz/reinício)
        model_path = os.path.join("models", f"{d}_fcn.h5")
        if os.path.exists(model_path):
            print(f"O modelo para {d} já existe. Pulando treinamento.")
            continue
            
        try:
            train_dataset(d)
        except Exception as e:
            print(f"Erro fatal no treinamento do dataset {d}: {e}")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    if len(sys.argv) > 1:
        # Treina um dataset específico (passado via argumento)
        dataset_name = sys.argv[1]
        train_dataset(dataset_name)
    else:
        # Treina todos os 128
        all_datasets = get_all_ucr_names()
        train_all(all_datasets)
