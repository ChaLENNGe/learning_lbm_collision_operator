import numpy as np

from lbm.stencil import LB_stencil


def compute_rho_u(num_samples, rho_min=0.95, rho_max=1.05, u_abs_min=0.0, u_abs_max=0.01):

    rho   = np.random.uniform(rho_min, rho_max, size=num_samples)
    u_abs = np.random.uniform(u_abs_min, u_abs_max, size=num_samples)
    theta = np.random.uniform(0, 2*np.pi, size=num_samples)

    ux = u_abs*np.cos(theta)
    uy = u_abs*np.sin(theta)
    u  = np.array([ux,uy]).transpose()

    return rho, u


def compute_f_rand(num_samples, sigma_min, sigma_max, c):

    Q  = 9
    K0 = 1/9.
    K1 = 1/6.

    #########################################

    f_rand = np.zeros((num_samples, Q))

    #########################################

    if sigma_min==sigma_max:
        sigma = sigma_min*np.ones(num_samples)
    else:
        sigma = np.random.uniform(sigma_min, sigma_max, size=num_samples)

    #########################################

    for i in range(num_samples):
        f_rand[i,:] = np.random.normal(0, sigma[i], size=(1,Q))

        rho_hat = np.sum(f_rand[i,:]       )
        ux_hat  = np.sum(f_rand[i,:]*c[:,0])
        uy_hat  = np.sum(f_rand[i,:]*c[:,1])

        f_rand[i,:] = f_rand[i,:] -K0*rho_hat -K1*ux_hat*c[:,0] -K1*uy_hat*c[:,1]

    return f_rand


def compute_f_pre_f_post(f_eq, f_neq, tau_min=1, tau_max=1):

    tau    = np.random.uniform(tau_min, tau_max, size=f_eq.shape[0])
    f_pre  = f_eq + f_neq

    f_post = f_pre + 1/tau[:,None]*(f_eq - f_pre)

    return tau, f_pre, f_post


def delete_negative_samples(f_eq, f_pre, f_post):

    i_neg_f_eq   = np.where(np.sum(f_eq  <0,axis=1) > 0)[0]
    i_neg_f_pre  = np.where(np.sum(f_pre <0,axis=1) > 0)[0]
    i_neg_f_post = np.where(np.sum(f_post<0,axis=1) > 0)[0]

    i_neg_f = np.concatenate( (i_neg_f_pre, i_neg_f_post, i_neg_f_eq) )

    f_eq   = np.delete(np.copy(f_eq)  , i_neg_f, 0)
    f_pre  = np.delete(np.copy(f_pre) , i_neg_f, 0)
    f_post = np.delete(np.copy(f_post), i_neg_f, 0)

    return f_eq, f_pre, f_post


def generate_trainset(n_samples, u_abs_min=1e-15, u_abs_max=0.01,
                      sigma_min=1e-15, sigma_max=5e-4,
                      tau_min=1, tau_max=1):
    """Algorithm 1 of arxiv.2212.06124: sample macroscopic fields, build
    f_pre = f_eq + f_neq and the LBGK f_post, keeping only samples with
    non-negative populations."""

    Q = 9
    c, w, cs2, compute_feq = LB_stencil()

    fPreLst  = np.empty( (n_samples, Q) )
    fPostLst = np.empty( (n_samples, Q) )
    fEqLst   = np.empty( (n_samples, Q) )

    idx = 0

    # loop until we get n_samples without negative populations
    while idx < n_samples:

        # get random values for macroscopic quantities
        rho, u = compute_rho_u(n_samples, u_abs_min=u_abs_min, u_abs_max=u_abs_max)

        rho = rho[:,np.newaxis]
        ux  = u[:,0][:,np.newaxis]
        uy  = u[:,1][:,np.newaxis]

        # compute the equilibrium distribution
        f_eq  = np.zeros((n_samples, 1, Q))
        f_eq  = compute_feq(f_eq, rho, ux, uy, c, w)[:,0,:]

        # compute a random non equilibrium part
        f_neq = compute_f_rand(n_samples, sigma_min, sigma_max, c)

        # apply BGK to f_pre = f_eq + f_neq
        tau , f_pre, f_post = compute_f_pre_f_post(f_eq, f_neq, tau_min, tau_max)

        # remove negative elements
        f_eq, f_pre, f_post = delete_negative_samples(f_eq, f_pre, f_post)

        # accumulate
        non_negatives = f_pre.shape[0]

        idx1        = min(idx+non_negatives, n_samples)
        to_be_added = min(n_samples-idx, non_negatives)

        fPreLst[ idx:idx1] = f_pre[ :to_be_added]
        fPostLst[idx:idx1] = f_post[:to_be_added]
        fEqLst[  idx:idx1] = f_eq[  :to_be_added]

        idx = idx + non_negatives

    return fPreLst, fPostLst, fEqLst


def load_data(fname):

    data = np.load(fname, allow_pickle=True)

    feq   = data['f_eq']
    fpre  = data['f_pre']
    fpost = data['f_post']

    return feq, fpre, fpost
