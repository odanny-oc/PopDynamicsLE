from typing import Callable, Literal
from warnings import warn
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
import scipy
import scipy.linalg
import scipy.sparse as sp
from scipy.linalg import expm


class Lattice_site:
    """
    Lattice model for population movement.

    Takes initial lattice field and velocity field configurations, and evolves them to requested time by Langevin equation derived from the Keldysh formulism of the Bose-Hubbard model

    ------------------------------------------------------------------------------------
    Inputs:
        positions: ndarray      Initial states of the lattice fields.

        velocities: ndarray     Initial velocities of the lattice fields.

        energy: ndarray         Energy profile of lattice. Offset for each lattice point.

        hop: ndarray            Hopping matrix for lattice. (Symmetric nearest neighbour).

        chemical_pot: float     Chemical potential of the system

        dissapation: ndarray    Dissapation per lattice site

        noise: float            Stength of stochastic white noise
        
    ------------------------------------------------------------------------------------
    """

    def __init__(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        energy: np.ndarray,
        hop: float,
        chemical_pot: float,
        dissapation: np.ndarray,
        noise: float,
        boundary_conditions: Literal["PBC", "OBC"] = "OBC",
        dt: float = 0,
        seed: int = 42,
    ):

        self.pos = positions
        self.vel = velocities
        self.energy = energy
        self.bc = boundary_conditions
        self.hop = hop
        self.diss = dissapation
        self.noise = noise
        self.chemical_pot = chemical_pot

        # Initialised with no acceleration
        self.dv = np.zeros_like(velocities)

        self.rng = np.random.default_rng(seed)

        self.lat_size = int(np.sqrt(len(self.pos)))
        self.lat_points = len(self.pos)

        self.hop_mat = self.hopping_matrix()

        self.M = self.matrix()
        self.M2 = self.M @ self.M

        self.time_series =[]
        self.dt = dt


        # Check that the energy matrix is positive definite (number of nearest neighbours * J > - mu - epsilon_max)
        check = -4 * self.hop_mat.max() - np.max(self.energy) - self.chemical_pot


        if check < 0:
            warn(f"""
                 Energy matrix is not positive definite. Check values of J, E, and mu. \n
                 -4J - E - mu > 0 \n
                 -4 {np.max(self.hop_mat)} - {np.max(self.energy)} - {self.chemical_pot} = {-4 * np.max(self.hop_mat) - np.max(self.energy) - self.chemical_pot}
                 """)


        self._exact_dt = None


    # Prepare block matrix once and only recompute it if dt changes
    def _ensure_exact(self):
        if self.dt <= 0:
            raise ValueError("Set dt > 0 before using the exact propagator")
        if self._exact_dt != self.dt:
            self._build_exact_matrix()
            self._exact_dt = self.dt


    def _build_exact_matrix(self):

        """
        Compute the exponential of the matrix with the noise once : for the evolve_exact_with_noise Van Loan method

        Defining the 2N vector:
        Y = (X V)

        we use the evolution scheme to derive

        ------------------
        dY = A Y dt + G dW 
        ------------------

        with <dW dW^T> = I dt, with I the N x N identity as dW is a N-vector and G a 2N x N matrix.
        
        A = [0, I]
             [-M^2, -M Gamma]

        G = [0]
             [sqrt{2 * noise} * M]]

        It's easily seen how this reduces to our original equation.
        """

        M = self.M.toarray()
        M2 = self.M2.toarray()

        N = self.lat_points
        n = 2 * N

        # Identity and zero matrix
        I = np.eye(N)
        Z = np.zeros((N, N))
    

        # Matrices of original equation
        A = np.block([[Z, I],
                      [-M2, -M @ np.diag(self.diss)]])


        G = np.vstack([Z, np.sqrt(2 * self.noise) * self.M @ np.diag(np.sqrt(self.diss))])
    
        # Block Matrix for solution
        B = np.block([[A, G @ G.T],
                      [np.zeros((n, n)), -A.T]])

        E = expm(B * self.dt)
    
        # Van Loan method

        self.Phi = E[:n, :n]

        Q = E[:n, n:] @ self.Phi.T
        Q = (Q + Q.T) / 2

        self.covariance = Q
    
        w, V = np.linalg.eigh(Q)
        self.Q_sqrt = V * np.sqrt(np.maximum(w, 0))


    def hopping_matrix(self):
        """
        Construct hopping matrix based on boundary conditions
        """

        L = self.lat_size
        h1 = sp.diags([np.ones(L - 1), np.ones(L - 1)], [1, -1])
        if self.bc == "PBC" and L > 2:
            h1 = h1 + sp.diags([np.ones(1), np.ones(1)], [L - 1, -(L - 1)], shape=(L, L))
        I = sp.identity(L)
        return (self.hop * (sp.kron(I, h1) + sp.kron(h1, I))).tocsr()


    def matrix(self, pos=None):
        """
        Define energy matrix
        """
        return -(self.hop_mat + sp.diags(self.energy + self.chemical_pot)).tocsr()

        
    def evolve_exact_with_noise(self, time: float, dt = None ):

        """
        Exact evolver using the Van Loan method
        """

        self._ensure_exact()

        N = self.lat_points
        for _ in range(int(time / self.dt)):
            self.time_series.append(self.pos.copy())
            Y = np.concatenate([self.pos, self.vel])
            noise_vec = self.rng.normal(size= 2 * N)
            Y = self.Phi @ Y + self.Q_sqrt @ noise_vec
            self.pos, self.vel = Y[:N], Y[N:]


    def evolve(self, time: float, dt: float = 0.01):

        """
        Evolve every field at once with matrix equation
        -----------------------------------------------
            X'' = - A^2 X - A Gamma X' + A Sigma(t)  
        -----------------------------------------------
        with the Euler semi-implicit method.
        
        time: float         Time to evolve to.
        dt: float           Time step to evolve in.

        """

        # Reset time series list if dt has changed
        if dt != self.dt:
            self.time_series = []

        self.dt = dt

        steps = int(time / dt)

        # Noise amplitude based on <sigma sigma> = 2T gamma delta(t-t')
        noise_amp = np.sqrt(2 * self.diss * self.noise * dt) 

        # Evolution loop
        for _ in range(steps):

            self.time_series.append(self.pos.copy())

            force = (
                -self.M2 @ self.pos
                - self.M @ (self.diss * self.vel)
            )

            self.vel += force * dt + self.M @ noise_amp * self.rng.normal(size=self.lat_points)
            self.pos += self.vel * dt


    def plot(self, ax: plt.axes.Axes):
        """
        Plot position on L x L lattice grid
        """

        pos_lat = np.abs(self.pos.reshape(self.lat_size, self.lat_size))**2

        ax.set_xlabel(r"$X$")

        ax.set_ylabel(r"$Y$")

        im = ax.imshow(pos_lat, origin="lower")

        cbar = ax.figure.colorbar(im, ax=ax, label="$|X|^2$")

        ax.legend(handles=[Line2D([], [], linestyle="none",
                          label=r"$\sum_i X_i = $" + f"{pos_lat.sum():.2f}")])


    def energy_profile(
            self, ax: plt.axes.Axes, contour_lines : int = 10, mode: Literal["imshow", "contour"] = "contour"
    ):
        """
        Plot energy landscape on L x L position grid like mountain map.
        """

        energy_lat = self.energy.reshape(self.lat_size, self.lat_size)

        ax.set_xlabel(r"$X$")

        ax.set_ylabel(r"$Y$")

        if mode == "imshow":
            im = ax.imshow(energy_lat, origin="lower", cmap="afmhot_r")
            cbar = ax.figure.colorbar(im, ax=ax, label="E")


        elif mode == "contour":
            vmin = np.min(energy_lat)
            vmax = np.max(energy_lat)


            if np.isclose(vmin, vmax):
                levels = np.linspace(vmin - 0.5, vmax + 0.5, contour_lines + 1)
            else:
                levels = np.linspace(vmin, vmax, contour_lines + 1)


            cont = ax.contourf(energy_lat, levels=levels, edgecolors = 'k', linewidth = 0.01, cmap = "afmhot_r")
            ax.set_aspect("equal")
            cbar = ax.figure.colorbar(cont, ax=ax, label="E")

        ax.set_title("Energy profile of lattice (Landscape)")


    def animate_lattice(
        self, time: float = 10, dt: float | None = None, method: Callable | None = None
    ):
        """
        Animate lattice position from initial to time passed.
        """

        # Lattice Parameters
        L = self.lat_size
        time_step = self.dt if dt is None else dt

        method = method if method is not None else self.evolve

        # Empty time series for fresh animation
        self.time_series = []
        method(time, time_step)

        abs_values = np.abs(self.time_series).reshape(-1, L , L)**2

        # Figure
        fig, ax = plt.subplots(figsize=(5,5))

        ax.set_title(f"{self.lat_points} Sites, Time = {time}")

        im = ax.imshow(abs_values[0], origin='lower', vmin = 0, vmax = np.percentile(abs_values, 99.5))
        cbar = fig.colorbar(im, ax=ax, label="$|X|^2$")
        ax.set_ylabel("Y")
        
        # Playback
        fps = 25    
        stride = max(1, int(round( 1 / (fps * time_step))))
        frame_ids = np.arange(0, len(abs_values), stride)


        def update_data(frame, method: Callable = method):
            im.set_data(abs_values[frame])
            ax.set_title(f"{self.lat_points} Sites, Time = {(0 + time_step * frame):.2f}")
            ax.set_xlabel(r"$\sum_i |X_i|^2 = $" + f"{abs(self.time_series[frame]).sum():.2f}")
            return (im,)

        ani = FuncAnimation(
            fig=fig,
            func=update_data,
            frames=frame_ids,
            interval=1000/fps,
        )

        return fig, ani


    def animate_lattice_sum(
        self, time: float = 10, dt: float | None = None, method: Callable | None = None
    ):
        """
        Animate lattice position from initial to time passed. With sum
        """

        # Lattice Parameters
        L = self.lat_size
        time_step = self.dt if dt is None else dt

        method = method if method is not None else self.evolve

        # Empty time series for fresh animation
        self.time_series = []

        method(time, time_step)

        abs_values = np.abs(self.time_series).reshape(-1, L , L)**2

        # Figure
        fig, (ax_lat, ax_sum) = plt.subplots(nrows = 1, ncols = 2, figsize=(15, 8))


        # Initialise Plot
        times = np.arange(0, len(self.time_series) * time_step, time_step)
        sums = [np.sum(pos) for pos in abs_values]
        (line,) = ax_sum.plot(times, sums)

        im = ax_lat.imshow(abs_values[0], origin='lower', vmin = 0, vmax = np.percentile(abs_values, 99.5))
        cbar = fig.colorbar(im, ax=ax_lat, label="X")

        # Figure Parameters
        ax_lat.set_title(f"{self.lat_points} Sites, Time = {time}")
        ax_sum.set_title(f"{self.lat_points} Sites, Time = {time}")

        ax_lat.set_ylabel("Y")
        ax_sum.set_xlabel('t')
        ax_sum.set_ylabel(r"$\sum_i |X_i|^2$")
        ax_sum.set_title("Sum evolution")
        ax_sum.grid(True)

        # Playback
        fps = 25    
        stride = max(1, int(round( 1 / (fps * time_step))))
        frame_ids = np.arange(0, len(abs_values), stride)


        def update_data(frame, method: Callable = method):
            im.set_data(abs_values[frame])
            ax_lat.set_xlabel(r"$\sum_i |X_i|^2 = $" + f"{sums[frame]:.2f}")

            line.set_data(times[:frame], sums[:frame])
            
            return (im,), (line,)

        ani = FuncAnimation(
            fig=fig,
            func=update_data,
            frames=frame_ids,
            interval=1000/fps,
        )

        return fig, ani
