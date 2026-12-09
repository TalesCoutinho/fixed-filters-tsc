import tensorflow as tf
import numpy as np

def build_h_resnet(input_shape, num_classes, fixed_filters=None, num_trainable_first_layer=64):
    """
    Constrói a Hybrid ResNet (H-ResNet) para Time Series Classification.
    A arquitetura padrão possui 3 blocos residuais.
    Se fixed_filters for fornecido, a primeira camada convolucional do primeiro bloco
    será a concatenação dos fixed_filters com os treináveis.
    """
    inputs = tf.keras.layers.Input(shape=input_shape)

    # --- Bloco Residual 1 (64 filtros) ---
    if fixed_filters is not None:
        kernel_size = 8
        num_fixed = fixed_filters.shape[0]
        
        fixed_weights = np.zeros((kernel_size, 1, num_fixed))
        for i in range(num_fixed):
            fixed_weights[:, 0, i] = np.ravel(fixed_filters[i])
            
        conv1_fixed_layer = tf.keras.layers.Conv1D(filters=num_fixed, kernel_size=kernel_size, padding='same', use_bias=False, trainable=False, name='conv1d_fixed')
        conv1_fixed = conv1_fixed_layer(inputs)
        conv1_fixed_layer.set_weights([fixed_weights])
        
        conv1_trainable_layer = tf.keras.layers.Conv1D(filters=num_trainable_first_layer, kernel_size=kernel_size, padding='same', use_bias=False, name='conv1d_trainable')
        conv1_trainable = conv1_trainable_layer(inputs)
        
        conv_x = tf.keras.layers.Concatenate(axis=-1)([conv1_fixed, conv1_trainable])
    else:
        conv_x = tf.keras.layers.Conv1D(filters=64, kernel_size=8, padding='same', name='conv1d_pure')(inputs)

    conv_x = tf.keras.layers.BatchNormalization()(conv_x)
    conv_x = tf.keras.layers.Activation('relu')(conv_x)

    conv_y = tf.keras.layers.Conv1D(filters=64, kernel_size=5, padding='same')(conv_x)
    conv_y = tf.keras.layers.BatchNormalization()(conv_y)
    conv_y = tf.keras.layers.Activation('relu')(conv_y)

    conv_z = tf.keras.layers.Conv1D(filters=64, kernel_size=3, padding='same')(conv_y)
    conv_z = tf.keras.layers.BatchNormalization()(conv_z)

    # Conexão Residual do Bloco 1 (usamos 1x1 conv pois o input tem 1 canal e a saída tem 64 + len(fixed_filters))
    shortcut_y = tf.keras.layers.Conv1D(filters=64, kernel_size=1, padding='same')(inputs)
    shortcut_y = tf.keras.layers.BatchNormalization()(shortcut_y)

    out_block_1 = tf.keras.layers.Add()([shortcut_y, conv_z])
    out_block_1 = tf.keras.layers.Activation('relu')(out_block_1)


    # --- Bloco Residual 2 (128 filtros) ---
    conv_x = tf.keras.layers.Conv1D(filters=128, kernel_size=8, padding='same')(out_block_1)
    conv_x = tf.keras.layers.BatchNormalization()(conv_x)
    conv_x = tf.keras.layers.Activation('relu')(conv_x)

    conv_y = tf.keras.layers.Conv1D(filters=128, kernel_size=5, padding='same')(conv_x)
    conv_y = tf.keras.layers.BatchNormalization()(conv_y)
    conv_y = tf.keras.layers.Activation('relu')(conv_y)

    conv_z = tf.keras.layers.Conv1D(filters=128, kernel_size=3, padding='same')(conv_y)
    conv_z = tf.keras.layers.BatchNormalization()(conv_z)

    shortcut_y = tf.keras.layers.Conv1D(filters=128, kernel_size=1, padding='same')(out_block_1)
    shortcut_y = tf.keras.layers.BatchNormalization()(shortcut_y)

    out_block_2 = tf.keras.layers.Add()([shortcut_y, conv_z])
    out_block_2 = tf.keras.layers.Activation('relu')(out_block_2)


    # --- Bloco Residual 3 (128 filtros) ---
    conv_x = tf.keras.layers.Conv1D(filters=128, kernel_size=8, padding='same')(out_block_2)
    conv_x = tf.keras.layers.BatchNormalization()(conv_x)
    conv_x = tf.keras.layers.Activation('relu')(conv_x)

    conv_y = tf.keras.layers.Conv1D(filters=128, kernel_size=5, padding='same')(conv_x)
    conv_y = tf.keras.layers.BatchNormalization()(conv_y)
    conv_y = tf.keras.layers.Activation('relu')(conv_y)

    conv_z = tf.keras.layers.Conv1D(filters=128, kernel_size=3, padding='same')(conv_y)
    conv_z = tf.keras.layers.BatchNormalization()(conv_z)

    shortcut_y = tf.keras.layers.Conv1D(filters=128, kernel_size=1, padding='same')(out_block_2)
    shortcut_y = tf.keras.layers.BatchNormalization()(shortcut_y)

    out_block_3 = tf.keras.layers.Add()([shortcut_y, conv_z])
    out_block_3 = tf.keras.layers.Activation('relu')(out_block_3)


    # --- Output Layer ---
    gap_layer = tf.keras.layers.GlobalAveragePooling1D()(out_block_3)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(gap_layer)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model
