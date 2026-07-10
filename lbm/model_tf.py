"""Keras implementation of the symmetry-preserving collision network.

Port of train_network.ipynb (updated for Keras 3): a shared MLP is applied to
the 8 D4-group transforms of the input, conserved moments are restored
algebraically, the inverse transforms are applied and the results averaged.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


def rmsre(y_true, y_pred, eps=1e-8):
    return tf.sqrt( tf.reduce_mean( tf.square( (y_true - y_pred) / (y_true + eps) ), axis=-1) )


def LBrot90(f, k=1):
    return tf.concat( [ f[:,0,None], tf.roll(f[:,1:5], k, axis=-1),
                                     tf.roll(f[:,5: ], k, axis=-1)
                      ], axis=-1 )

def LBmirror(f):
    return tf.concat( [f[:,0, None], f[:,1, None], f[:,4, None],
                       f[:,3, None], f[:,2, None], f[:,8, None],
                       f[:,7, None], f[:,6, None], f[:,5, None]
                       ], axis=-1 )


class D4Symmetry(keras.layers.Layer):
    def call(self, x):

        y = [x               ,
             LBrot90(x, k=1 ),
             LBrot90(x, k=2 ),
             LBrot90(x, k=3 ),
             LBmirror(x               ),
             LBmirror(LBrot90(x, k=1 )),
             LBmirror(LBrot90(x, k=2 )),
             LBmirror(LBrot90(x, k=3 ))]

        return y


class D4AntiSymmetry(keras.layers.Layer):
    def call(self, x):

        y = [x[0],
             LBrot90(x[1], k=-1 ),
             LBrot90(x[2], k=-2 ),
             LBrot90(x[3], k=-3 ),
             LBmirror(x[4])                ,
             LBrot90(LBmirror(x[5]), k=-1 ),
             LBrot90(LBmirror(x[6]), k=-2 ),
             LBrot90(LBmirror(x[7]), k=-3 )]

        return y


class AlgReconstruction(keras.layers.Layer):
    """Overwrite populations 2, 5, 8 so that density and momentum of the
    prediction match the pre-collision values exactly."""

    def call(self, fpre, fpred):

        df  = fpred - fpre

        df2 =       -(df[:,0]+2*df[:,3]+  df[:,4]+2*df[:,6]+2*df[:,7])
        df5 =    0.5*(df[:,0]+3*df[:,3]+2*df[:,4]+2*df[:,6]+4*df[:,7]-df[:,1])
        df8 =   -0.5*(df[:,0]+  df[:,1]+  df[:,3]+2*df[:,4]+2*df[:,7])

        df = tf.concat( [ df[:, 0, None],
                          df[:, 1, None],
                          df2[:,None],
                          df[:, 3, None],
                          df[:, 4, None],
                          df5[:,None],
                          df[:, 6, None],
                          df[:, 7, None],
                          df8[:,None]
                        ], axis=-1 )

        res = fpre + df

        return res


def sequential_model(Q=9, n_hidden_layers=2, n_per_layer=50, activation="relu",
                     ll_activation="linear", bias=False):

    model = Sequential()

    model.add(keras.Input(shape=(Q,)))
    model.add(Dense(n_per_layer, activation=activation, use_bias=bias, kernel_initializer = "he_uniform"))

    for jj in range(n_hidden_layers):
        model.add(Dense(n_per_layer, activation=activation, use_bias=bias, kernel_initializer = "he_uniform"))

    model.add(Dense(Q, activation=ll_activation, use_bias=bias, kernel_initializer = "he_uniform"))

    return model


def create_model(loss=rmsre, optimizer="adam", Q=9,
                 n_hidden_layers=2, n_per_layer=50, activation="relu",
                 ll_activation="softmax", bias=False):

    the_input = keras.Input(shape=(Q,))

    seq_model = sequential_model(Q, n_hidden_layers, n_per_layer,
                                 activation, ll_activation, bias)

    input_lst  = D4Symmetry()(the_input)

    output_lst = [seq_model(x) for k, x in enumerate(input_lst) ]

    output_lst = [AlgReconstruction()(input_lst[k], x) for k, x in enumerate(output_lst) ]

    output_lst = D4AntiSymmetry()(output_lst)

    the_output = layers.Average()(output_lst)

    model = keras.Model(inputs=the_input, outputs=the_output)

    model.compile(loss=loss, optimizer=optimizer)

    return model


def load_model(weights_path, **kwargs):
    """Rebuild the architecture and load weights (avoids custom-layer
    serialization); pass the same create_model kwargs used at training."""
    model = create_model(**kwargs)
    model.load_weights(weights_path)
    return model
