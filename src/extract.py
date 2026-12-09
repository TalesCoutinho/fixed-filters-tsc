import os
import glob
import numpy as np
import tensorflow as tf

def extract_filters():
    os.makedirs("results", exist_ok=True)
    model_files = glob.glob("models/*_fcn.h5")
    
    all_filters = []
    
    for model_file in model_files:
        print(f"Extracting weights from {model_file}...")
        model = tf.keras.models.load_model(model_file)
        
        # Dynamically find the first Conv1D layer
        conv1_layer = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.Conv1D):
                conv1_layer = layer
                break
                
        if conv1_layer is None:
            print(f"Could not find a Conv1D layer in {model_file}")
            continue
            
        # Weights is a list: [kernel_weights, bias_weights] 
        # But we used use_bias=False, so it's just [kernel_weights]
        # Shape of kernel in Keras: (kernel_size, in_channels, out_filters)
        weights = conv1_layer.get_weights()[0]
        
        # For standard univariate 1D time series, shape is (8, 1, 128)
        # We squeeze the in_channels if it's 1
        # and transpose to (num_filters, kernel_size) -> (128, 8)
        
        if weights.shape[1] == 1:
            filters = np.squeeze(weights, axis=1) # Shape: (8, 128)
            filters = filters.T # Shape: (128, 8)
            all_filters.append(filters)
            print(f"Extracted {filters.shape[0]} filters of size {filters.shape[1]}")
        else:
            print(f"Warning: expected 1 input channel, got {weights.shape[1]}")
            
    if all_filters:
        # Concatenate all extracted filters
        stacked_filters = np.vstack(all_filters)
        print(f"\nTotal filters extracted across all models: {stacked_filters.shape}")
        
        # Save them
        np.save("results/extracted_filters_raw.npy", stacked_filters)
        print("Saved raw filters to results/extracted_filters_raw.npy")
    else:
        print("No filters extracted. Make sure models were saved in models/ directory.")

if __name__ == "__main__":
    extract_filters()
