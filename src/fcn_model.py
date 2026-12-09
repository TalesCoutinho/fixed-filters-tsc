import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, ReLU, GlobalAveragePooling1D, Dense

def build_fcn(input_shape, num_classes):
    """
    Builds the standard Fully Convolutional Network (FCN) for Time Series Classification.
    According to Wang et al. (2017) and as used by Ismail-Fawaz et al. (2022).
    
    Args:
        input_shape: tuple of (n_timepoints, n_channels)
        num_classes: integer, number of unique classes
        
    Returns:
        A compiled tf.keras Model.
    """
    input_layer = Input(shape=input_shape)

    # First Convolutional Block
    # Ismail-Fawaz et al. set use_bias=False for convolutions
    conv1 = Conv1D(filters=128, kernel_size=8, padding='same', use_bias=False)(input_layer)
    conv1 = BatchNormalization()(conv1)
    conv1 = ReLU()(conv1)

    # Second Convolutional Block
    conv2 = Conv1D(filters=256, kernel_size=5, padding='same', use_bias=False)(conv1)
    conv2 = BatchNormalization()(conv2)
    conv2 = ReLU()(conv2)

    # Third Convolutional Block
    conv3 = Conv1D(filters=128, kernel_size=3, padding='same', use_bias=False)(conv2)
    conv3 = BatchNormalization()(conv3)
    conv3 = ReLU()(conv3)

    # Global Average Pooling
    gap = GlobalAveragePooling1D()(conv3)

    # Classification Layer
    output_layer = Dense(num_classes, activation='softmax')(gap)

    model = tf.keras.models.Model(inputs=input_layer, outputs=output_layer)
    
    # Compile model
    optimizer = tf.keras.optimizers.Adam()
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
                  
    return model
