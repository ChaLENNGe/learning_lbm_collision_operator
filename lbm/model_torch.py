"""PyTorch port of the symmetry-preserving collision network in model_tf.py.

Same architecture: a shared MLP applied to the 8 D4-group transforms of the
input, algebraic reconstruction of the conserved moments, inverse transforms,
average. he_uniform init and no biases, matching the Keras version.
"""
import torch
from torch import nn


def rmsre(y_true, y_pred, eps=1e-8):
    return torch.sqrt( torch.mean( torch.square( (y_true - y_pred) / (y_true + eps) ), dim=-1) )


def LBrot90(f, k=1):
    return torch.cat( [ f[:,0,None], torch.roll(f[:,1:5], k, dims=-1),
                                     torch.roll(f[:,5: ], k, dims=-1)
                      ], dim=-1 )

_MIRROR_IDX = [0, 1, 4, 3, 2, 8, 7, 6, 5]

def LBmirror(f):
    return f[:, _MIRROR_IDX]


def d4_symmetry(x):
    return [x               ,
            LBrot90(x, k=1 ),
            LBrot90(x, k=2 ),
            LBrot90(x, k=3 ),
            LBmirror(x               ),
            LBmirror(LBrot90(x, k=1 )),
            LBmirror(LBrot90(x, k=2 )),
            LBmirror(LBrot90(x, k=3 ))]


def d4_antisymmetry(x):
    return [x[0],
            LBrot90(x[1], k=-1 ),
            LBrot90(x[2], k=-2 ),
            LBrot90(x[3], k=-3 ),
            LBmirror(x[4])                ,
            LBrot90(LBmirror(x[5]), k=-1 ),
            LBrot90(LBmirror(x[6]), k=-2 ),
            LBrot90(LBmirror(x[7]), k=-3 )]


def alg_reconstruction(fpre, fpred):
    """Overwrite populations 2, 5, 8 so that density and momentum of the
    prediction match the pre-collision values exactly."""

    df  = fpred - fpre

    df2 =       -(df[:,0]+2*df[:,3]+  df[:,4]+2*df[:,6]+2*df[:,7])
    df5 =    0.5*(df[:,0]+3*df[:,3]+2*df[:,4]+2*df[:,6]+4*df[:,7]-df[:,1])
    df8 =   -0.5*(df[:,0]+  df[:,1]+  df[:,3]+2*df[:,4]+2*df[:,7])

    df = torch.cat( [ df[:, 0, None],
                      df[:, 1, None],
                      df2[:,None],
                      df[:, 3, None],
                      df[:, 4, None],
                      df5[:,None],
                      df[:, 6, None],
                      df[:, 7, None],
                      df8[:,None]
                    ], dim=-1 )

    return fpre + df


class CollisionNet(nn.Module):

    def __init__(self, Q=9, n_hidden_layers=2, n_per_layer=50, bias=False):
        super().__init__()

        layers = [nn.Linear(Q, n_per_layer, bias=bias), nn.ReLU()]
        for jj in range(n_hidden_layers):
            layers += [nn.Linear(n_per_layer, n_per_layer, bias=bias), nn.ReLU()]
        layers += [nn.Linear(n_per_layer, Q, bias=bias), nn.Softmax(dim=-1)]

        self.mlp = nn.Sequential(*layers)

        # he_uniform, as in the Keras version
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')

    def forward(self, x):

        input_lst  = d4_symmetry(x)

        output_lst = [self.mlp(xg) for xg in input_lst]

        output_lst = [alg_reconstruction(input_lst[k], yg) for k, yg in enumerate(output_lst)]

        output_lst = d4_antisymmetry(output_lst)

        return torch.mean(torch.stack(output_lst), dim=0)


def load_model(weights_path, **kwargs):
    model = CollisionNet(**kwargs).to(torch.float64)
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    return model
