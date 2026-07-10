#!/usr/bin/env python
"""Train the TensorFlow/Keras collision network on a generated dataset.

Headless port of train_network.ipynb.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",    default="output/example_dataset.npz")
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--batch-size", type=int,   default=32)
    parser.add_argument("--patience",   type=int,   default=50)
    parser.add_argument("--test-size",  type=float, default=0.3)
    parser.add_argument("--seed",       type=int,   default=None)
    parser.add_argument("--verbose",    type=int,   default=2)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--output-name", default="tf_model.weights.h5")
    args = parser.parse_args()

    # import after argparse so --help stays fast
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.model_selection import train_test_split

    from lbm.dataset import load_data
    from lbm.model_tf import create_model

    # set precision (default is 'float32')
    keras.backend.set_floatx('float64')

    if args.seed is not None:
        keras.utils.set_random_seed(args.seed)

    # read training dataset
    feq, fpre, fpost = load_data(args.dataset)

    # normalize data on density
    fpre  = fpre  / np.sum(fpre,axis=1)[:,np.newaxis]
    fpost = fpost / np.sum(fpost,axis=1)[:,np.newaxis]

    # split train and test set
    fpre_train, fpre_test, fpost_train, fpost_test = train_test_split(
        fpre, fpost, test_size=args.test_size, shuffle=True, random_state=args.seed)

    model = create_model()

    os.makedirs(args.output_dir, exist_ok=True)
    weights_path = os.path.join(args.output_dir, args.output_name)

    callbacks = [
        # EarlyStopping
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                      restore_best_weights=True),
        # Save weights on file when improving the validation loss
        keras.callbacks.ModelCheckpoint(filepath=weights_path, monitor="val_loss",
                                        save_best_only=True, save_weights_only=True),
    ]

    hist = model.fit(fpre_train, fpost_train,
                     epochs=args.epochs, verbose=args.verbose, callbacks=callbacks,
                     validation_data=(fpre_test, fpost_test), batch_size=args.batch_size)

    # EarlyStopping restored the best weights; persist them
    model.save_weights(weights_path)
    test_loss = model.evaluate(fpre_test, fpost_test, verbose=0)
    print(f"Best-weight test loss: {test_loss:.6e}")
    print(f"Saved weights to {weights_path}")

    plt.semilogy( hist.history['loss']    , lw=3, label='Training'   )
    plt.semilogy( hist.history['val_loss'], lw=3, label='Validation' )
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend(loc='best', frameon=False)
    fig_path = os.path.join(args.output_dir, "tf_loss_history.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Saved loss history to {fig_path}")


if __name__ == "__main__":
    main()
