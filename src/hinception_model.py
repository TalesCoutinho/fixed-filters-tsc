import tensorflow as tf
import numpy as np

def inception_module(input_tensor, stride=1, use_bottleneck=True):
    """
    Bloco Inception original (Fawaz et al., 2019)
    """
    channels = input_tensor.shape[-1]
    
    if use_bottleneck and int(channels) > 1:
        bottleneck = tf.keras.layers.Conv1D(filters=32, kernel_size=1, padding='same', activation='linear', use_bias=False)(input_tensor)
    else:
        bottleneck = input_tensor
        
    conv_list = []
    kernel_sizes = [10, 20, 40]
    for k in kernel_sizes:
        conv_list.append(tf.keras.layers.Conv1D(filters=32, kernel_size=k, strides=stride, padding='same', activation='linear', use_bias=False)(bottleneck))
        
    max_pool = tf.keras.layers.MaxPool1D(pool_size=3, strides=stride, padding='same')(input_tensor)
    conv_max = tf.keras.layers.Conv1D(filters=32, kernel_size=1, padding='same', activation='linear', use_bias=False)(max_pool)
    conv_list.append(conv_max)
    
    x = tf.keras.layers.Concatenate(axis=-1)(conv_list)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    return x

def shortcut_layer(input_tensor, out_tensor):
    """
    Conexão residual do InceptionTime
    """
    shortcut = tf.keras.layers.Conv1D(filters=int(out_tensor.shape[-1]), kernel_size=1, padding='same', use_bias=False)(input_tensor)
    shortcut = tf.keras.layers.BatchNormalization()(shortcut)
    
    x = tf.keras.layers.Add()([shortcut, out_tensor])
    x = tf.keras.layers.Activation('relu')(x)
    return x

def build_h_inception_time(input_shape, num_classes, fixed_filters, num_trainable_first_layer=32, depth=6):
    """
    H-InceptionTime:
    - Camada híbrida na entrada (Filtros Fixos + Treináveis)
    - Concatenação
    - 'depth' blocos Inception com conexão residual a cada 3 blocos
    """
    inputs = tf.keras.layers.Input(shape=input_shape)
    
    kernel_size_hybrid = 8
    num_fixed = fixed_filters.shape[0]
    
    # Prepara os pesos fixos
    fixed_weights = np.zeros((kernel_size_hybrid, 1, num_fixed))
    for i in range(num_fixed):
        fixed_weights[:, 0, i] = np.ravel(fixed_filters[i])
        
    # Camada Híbrida: Ramo Fixo
    conv1_fixed_layer = tf.keras.layers.Conv1D(filters=num_fixed, kernel_size=kernel_size_hybrid, padding='same', use_bias=False, trainable=False)
    conv1_fixed = conv1_fixed_layer(inputs)
    conv1_fixed_layer.set_weights([fixed_weights])
    
    # Camada Híbrida: Ramo Treinável
    conv1_trainable_layer = tf.keras.layers.Conv1D(filters=num_trainable_first_layer, kernel_size=kernel_size_hybrid, padding='same', use_bias=False)
    conv1_trainable = conv1_trainable_layer(inputs)
    
    # Concatenar as features na entrada
    x = tf.keras.layers.Concatenate(axis=-1)([conv1_fixed, conv1_trainable])
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    
    # Blocos Inception
    input_res = x
    for d in range(depth):
        x = inception_module(x)
        if d % 3 == 2:
            x = shortcut_layer(input_res, x)
            input_res = x
            
    # Classificador Global
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model
