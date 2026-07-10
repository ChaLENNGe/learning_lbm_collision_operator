"""Taylor-Green vortex LBM simulation with a pluggable collision operator.

Port of lbml_simulation.ipynb. The collision operator is a callable mapping
density-normalized pre-collision populations (N, 9) to post-collision
populations (N, 9), so any backend (Keras, PyTorch, analytic BGK) can be
plugged in.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lbm.stencil import LB_stencil


def taylor_green_ic(nx, ny, u0):

    a = b = 1.0

    ix, iy = np.meshgrid(range(nx), range(ny), indexing='ij')

    x = 2.0*np.pi*(ix / nx)
    y = 2.0*np.pi*(iy / ny)

    ux =  1.0 * u0 * np.sin(a*x) * np.cos(b*y);
    uy = -1.0 * u0 * np.cos(a*x) * np.sin(b*y);

    rho = np.ones( (nx, ny))

    return rho, ux, uy


def run_simulation(collide, nx=32, ny=32, niter=1000, dumpit=100, u0=0.01):
    """Run the Taylor-Green simulation; returns (dumpfile, mass_err) where
    dumpfile rows are (t, rho, ux, uy) per lattice site."""

    Q = 9
    c, w, cs2, compute_feq = LB_stencil()

    rho, ux, uy = taylor_green_ic(nx, ny, u0)

    feq = np.zeros((nx, ny, Q))
    feq = compute_feq(feq, rho, ux, uy, c, w)

    f1 = np.copy(feq)
    f2 = np.copy(feq)

    ###########################################################
    # Collect stats
    ndumps   = int(niter//dumpit)
    dumpfile = np.zeros( (ndumps*nx*ny, 4 ) )

    def data_collector(t, ux, uy, rho):
        it   = t // dumpit
        idx0 =  it   *(nx*ny)
        idx1 = (it+1)*(nx*ny)
        dumpfile[idx0:idx1, 0] = t
        dumpfile[idx0:idx1, 1] = rho.reshape(nx*ny)
        dumpfile[idx0:idx1, 2] = ux.reshape( nx*ny)
        dumpfile[idx0:idx1, 3] = uy.reshape( nx*ny)

    ###########################################################

    data_collector(0, ux, uy, rho)

    m_initial = np.sum(f1.flatten())

    ###########################################################
    # Loop on time steps
    for t in range(1, niter):

        # streaming
        for ip in range(Q):
            f1[:, :, ip] = np.roll(np.roll(f2[:, :, ip], c[ip, 0], axis=0), c[ip, 1], axis=1)

        # Calculate density
        rho = np.sum(f1, axis=2)

        # Calculate velocity
        ux = (1./rho)*np.einsum('ijk,k', f1, c[:,0])
        uy = (1./rho)*np.einsum('ijk,k', f1, c[:,1])

        #########################################
        # collision step
        #########################################

        # Normalize input data
        fpre = f1.reshape( (nx*ny, Q) )
        norm = np.sum(fpre, axis=1)[:,np.newaxis]
        fpre = fpre / norm

        f2 = collide(fpre)

        # Rescale output
        f2 = norm*f2
        f2 = f2.reshape( (nx, ny, Q) )

        #########################################

        # Collect data
        if (t % dumpit) == 0:
            data_collector(t, ux, uy, rho)

    m_final = np.sum(f2.flatten())

    mass_err = np.abs(m_initial-m_final)/m_initial

    return dumpfile, mass_err


def bgk_collide(tau):
    """Analytic LBGK collision on normalized populations, for reference runs."""

    Q = 9
    c, w, cs2, compute_feq = LB_stencil()

    def collide(fpre):
        n = fpre.shape[0]
        rho = np.sum(fpre, axis=1)[:,np.newaxis]
        ux  = (np.sum(fpre*c[:,0], axis=1)[:,np.newaxis]) / rho
        uy  = (np.sum(fpre*c[:,1], axis=1)[:,np.newaxis]) / rho
        feq = np.zeros((n, 1, Q))
        feq = compute_feq(feq, rho, ux, uy, c, w)[:,0,:]
        return fpre + 1./tau*(feq - fpre)

    return collide


def plot_decay(dumpfile, nx, niter, dumpit, tau, fname):
    """Average velocity magnitude decay vs the analytic solution."""

    _, _, cs2, _ = LB_stencil()

    def sol(t, L, F0, nu): return F0*np.exp(-2*nu*t / (L / (2*np.pi))**2  )

    fig = plt.figure(figsize=(3.46*3, 2.14*3))
    ax  = fig.add_subplot(111)

    tLst = np.arange(0, niter, dumpit)

    F0 = None
    for i, t in enumerate( tLst ):

        ux  = dumpfile[dumpfile[:,0]==t, 2]
        uy  = dumpfile[dumpfile[:,0]==t, 3]

        Ft = np.average( (ux**2 + uy**2)**0.5  )

        if i == 0:
            F0 = Ft
            ax.semilogy( t, Ft, 'ob', label='lbm')
        else:
            ax.semilogy( t, Ft, 'ob')

    nu = (tau-0.5)*(cs2)

    ax.semilogy(tLst, sol(tLst, nx, F0, nu), linewidth=2.0, linestyle='--', color='r' , label='analytic')

    ax.set_xlabel(r'$t~\rm{[L.U.]}$'      , fontsize=16)
    ax.set_ylabel(r'$\langle |u| \rangle$', fontsize=16, rotation=90, labelpad=0)

    ax.legend(loc='best', frameon=False, prop={'size' : 16})

    ax.tick_params(which="both",direction="in",top="on",right="on",labelsize=14)

    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_velocity_fields(dumpfile, nx, ny, niter, dumpit, fname_pattern):
    """Velocity magnitude + streamlines per dump; fname_pattern must contain
    one integer placeholder, e.g. 'field_{:04d}.png'."""

    X, Y = np.meshgrid(np.arange(0, nx),
                       np.arange(0, ny)
                       )

    tLst = np.arange(0, niter, dumpit)

    for i, t in enumerate( tLst ):

        fig = plt.figure(figsize=(3.46*3, 2.14*3))
        ax  = fig.add_subplot(111)

        ux  = dumpfile[dumpfile[:,0]==t, 2].reshape( (nx,ny) )
        uy  = dumpfile[dumpfile[:,0]==t, 3].reshape( (nx,ny) )

        u = (ux**2 + uy**2)**0.5

        im = ax.imshow(u)

        ax.streamplot(X, Y, ux, uy, density = 0.5, color='w')

        fig.colorbar(im, ax=ax, orientation='vertical', pad=0, shrink=0.69)

        ax.set_title(f"Iteration {t}", size=16)

        fig.savefig(fname_pattern.format(t), dpi=150, bbox_inches="tight")
        plt.close(fig)
