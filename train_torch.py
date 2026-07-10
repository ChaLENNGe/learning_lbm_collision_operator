#!/usr/bin/env python
"""Train the PyTorch collision network on a generated dataset.

Mirrors train_tf.py: same data pipeline, loss (RMSRE), Adam, early stopping
on validation loss with best-weight restore, float64.
"""
import argparse
import copy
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
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--seed",       type=int,   default=None)
    parser.add_argument("--verbose",    type=int,   default=1)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--output-name", default="torch_model.pt")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split

    from lbm.dataset import load_data
    from lbm.model_torch import CollisionNet, rmsre

    torch.set_default_dtype(torch.float64)

    if args.seed is not None:
        torch.manual_seed(args.seed)

    # read training dataset
    feq, fpre, fpost = load_data(args.dataset)

    # normalize data on density
    fpre  = fpre  / np.sum(fpre,axis=1)[:,np.newaxis]
    fpost = fpost / np.sum(fpost,axis=1)[:,np.newaxis]

    # split train and test set
    fpre_train, fpre_test, fpost_train, fpost_test = train_test_split(
        fpre, fpost, test_size=args.test_size, shuffle=True, random_state=args.seed)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(fpre_train), torch.from_numpy(fpost_train)),
        batch_size=args.batch_size, shuffle=True)

    fpre_test  = torch.from_numpy(fpre_test)
    fpost_test = torch.from_numpy(fpost_test)

    model     = CollisionNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"loss": [], "val_loss": []}
    best_val    = float("inf")
    best_state  = None
    since_best  = 0

    for epoch in range(args.epochs):

        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = torch.mean(rmsre(yb, model(xb)))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()*xb.shape[0]
        train_loss /= len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = torch.mean(rmsre(fpost_test, model(fpre_test))).item()

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if args.verbose:
            print(f"epoch {epoch+1:4d}/{args.epochs} "
                  f"loss {train_loss:.6e}  val_loss {val_loss:.6e}")

        # EarlyStopping with best-weight restore
        if val_loss < best_val:
            best_val   = val_loss
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if since_best >= args.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)

    os.makedirs(args.output_dir, exist_ok=True)
    weights_path = os.path.join(args.output_dir, args.output_name)
    torch.save(model.state_dict(), weights_path)

    print(f"Best-weight test loss: {best_val:.6e}")
    print(f"Saved weights to {weights_path}")

    plt.semilogy( history['loss']    , lw=3, label='Training'   )
    plt.semilogy( history['val_loss'], lw=3, label='Validation' )
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend(loc='best', frameon=False)
    fig_path = os.path.join(args.output_dir, "torch_loss_history.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Saved loss history to {fig_path}")


if __name__ == "__main__":
    main()
