from typing import Callable
import matplotlib.pyplot as plt
import numpy as np
import scipy
from kftpopdynamics.lattice_class import Lattice_site
from matplotlib.animation import FuncAnimation


class Test_Lattice(Lattice_site):


    def _abs_animate_lattice_sum(
        self, time: float = 10, dt: float = 0.01, method: Callable | None = None
    ):
        """
        Animate lattice position with the sum of |X_i|.
        """
        steps = int(time / dt)
        
        fig, (ax_lat, ax_sum) = plt.subplots(nrows = 1, ncols = 2, figsize = (10.5, 4.6))

        ax_lat.set_title(f"{self.lat_points} Sites, Time = {time}, Magnitude of X")
        ax_sum.set_title(f"{self.lat_points} Sites, Time = {time}")

        method = method if method is not None else self.evolve

        im = ax_lat.imshow(abs(self.pos).reshape(self.lat_size, self.lat_size), origin='lower')
        cbar = fig.colorbar(im, ax=ax_lat, label="X")
        ax_lat.set_ylabel("Y")
        
        
        times = [0]
        sums = [abs(self.pos).sum()]
        (line,) = ax_sum.plot(times, sums)
        ax_sum.set_xlim(0, time)
        ax_sum.set_ylim(0, 100)
        ax_sum.set_xlabel('t')
        ax_sum.set_ylabel(r"$\sum_i |X_i|$")
        ax_sum.set_title("Sum evolution")
        ax_sum.grid(True)
        

        def update_data(frame, method: Callable = method):
            method(dt, dt)
            im.set_data(abs(self.pos).reshape(self.lat_size, self.lat_size))
            im.autoscale()
            ax_lat.set_xlabel(r"$\sum_i |X_i| = $" + f"{abs(self.pos).sum():.2f}")

            times.append((frame+1)*dt)
            sums.append(abs(self.pos).sum())
            line.set_data(times, sums)
            #ax_sum.relim()
            #ax_sum.autoscale()
            
            return im, line

        ani = FuncAnimation(
            fig=fig,
            func=update_data,
            frames=steps,
            interval=40,
        )

        return fig, ani


    def _abs_animate_lattice(
        self, time: float = 10, dt: float = 0.01, method: Callable | None = None
    ):
        """
        Animate lattice position from initial to time passed of X and |X|.
        """

        steps = int(time / dt)

        fig, ax = plt.subplots(1, 2, figsize=(15,8))

        ax[0].set_title(f"{self.lat_points} Sites, Time = {time}")
        ax[1].set_title(f"{self.lat_points} Sites, Time = {time}, Magnitude of X")

        method = method if method is not None else self.evolve

        im = ax[0].imshow(self.pos.reshape(self.lat_size, self.lat_size), origin='lower')
        im1 = ax[1].imshow(abs(self.pos).reshape(self.lat_size, self.lat_size), origin='lower')
        cbar = fig.colorbar(im, ax=ax[0], label="X")
        cbar = fig.colorbar(im1, ax=ax[1], label="|X|")
        ax[0].set_ylabel("Y")
        ax[1].set_ylabel("Y")


        def update_data(frame, method: Callable = method):
            method(dt, dt)
            im.set_data(self.pos.reshape(self.lat_size, self.lat_size))
            im.autoscale()
            im1.set_data(abs(self.pos).reshape(self.lat_size, self.lat_size))
            im1.autoscale()
            ax[0].set_xlabel(r"$\sum_i X_i = $" + f"{self.pos.sum():.2f}")
            ax[1].set_xlabel(r"$\sum_i |X_i| = $" + f"{abs(self.pos).sum():.2f}")
            return (im, im1)

        ani = FuncAnimation(
            fig=fig,
            func=update_data,
            frames=steps,
            interval=40,
        )

        return fig, ani


    def _evolve_by_index(self, time: float, dt: float = 0.01):
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            for ind in range(len(self.pos)):
                dV[ind] = (((self.energy[ind] * self.pos[ind])
                  # Vertical Hopping Pos
                  + (self.hop[(ind+1) % self.lat_points, ind] * self.pos[(ind + self.lat_size) % self.lat_points] + self.hop[(ind-1) % self.lat_points, ind] * self.pos[(ind - self.lat_size) % self.lat_points])
                  # Horizontal Hopping Pos
                  + (self.hop[ind, (ind+1) % self.lat_points] * self.pos[(ind+1) % self.lat_points] + self.hop[ind, (ind-1) % self.lat_points] * self.pos[(ind - 1) % self.lat_points])
                  # Dissapation
                  - self.diss[ind] * self.vel[ind]) * dt
                  # Vertical Hopping Acc
                  + (self.hop[(ind+1) % self.lat_points, ind] * self.dv[(ind + self.lat_size) % self.lat_points] + self.hop[(ind-1) % self.lat_points, ind] * self.dv[(ind - self.lat_size) % self.lat_points])
                  # Horizontal Hopping Acc
                  + (self.hop[ind, (ind+1) % self.lat_points] * self.dv[(ind+1) % self.lat_points] + self.hop[ind, (ind-1) % self.lat_points] * self.dv[(ind - 1) % self.lat_points])
                 )/(2 + self.energy[ind])


            self.dv = dV.copy()
            self.vel += self.dv

            # Add stochastic noise
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(self.lat_points)

            self.pos += self.vel * dt



    def _evolve_approx_scheme(self, time: float, dt: float = 0.01):
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            dV = (( self.chemical_pot**2 * (self.energy + self.chemical_pot) * self.pos + self.chemical_pot**2 * (self.hop @ self.pos) - self.diss * self.vel) * dt - (self.hop @ self.dv)) /(self.energy - self.chemical_pot)

            self.dv = dV.copy()
            self.vel += self.dv

            # Add stochastic noise
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(size=self.lat_points)

            self.pos += self.vel * dt

    
    def evolve_exact (self, time: float, dt: float = 0.01):
        """
            The goal is to resolve the Langevin equation :
            dV/dt = -A**2 * X - A * diffusion * V + noise(t)
            we set down Y = (X, V) so the equation becomes dY/dt = MY + noise(t)
            with M = [[0, identity],
                      [-A**2, -A*diffusion]]
            so the solution is Y(t+dt) = exp(M * dt) * Y(t) + white_noise
            so we get V(t+dt) so we can deduce X(t+dt)
        """
        

        exp_dt = self.exp

        steps = int(time / dt)
        
        for n in range (steps):
            
            Y_t = np.concatenate([self.pos, self.vel])
            Y_tdt = exp_dt @ Y_t
            Y_tdt = np.reshape(Y_tdt, (2,self.lat_points))
            self.vel = Y_tdt[1]
            dv = np.sqrt(2 * self.noise * dt) * np.random.normal(self.lat_points) # Add stochastic noise
            self.vel += dv
            self.pos = Y_tdt[0] + dv * dt



    def evolve_exact_with_noise(self, time: float, dt: float = 0.01):

        """
        Exact time evolution of the linear Langevin equation:

            dX = V dt
            dV = (-A^2 X - A @ diss @ V) dt + sqrt(2D) dW

        The stochastic evolution is integrated exactly over each
        time step using the Van Loan method.
        """

        # Time evolution
        t = 0.0

        N = self.lat_points

        # Construct dynamical matrix M
        I = np.eye(N)
        Z = np.zeros((N, N))
        Z2 = np.zeros((2*N, 2*N))

        M = np.block([
            [Z, I],
            [-self.M2, -self.M @ np.diag(self.diss)]
        ])

        # Noise matrix G
        D = self.noise
        G = np.vstack([
            Z,
            np.sqrt(2 * D) * I
        ])

        # Covariance matrix for the continuous noise
        C = G @ G.T

        # Matrix exponential
        self.block_matrix = np.block([
            [M, C],
            [Z2, -M.T]
        ])


        while t < time:

            E = scipy.linalg.expm(self.block_matrix * dt)

            # Transition matrix
            Phi = E[:2*self.lat_points, :2*self.lat_points]

            # Covariance of integrated noise
            S = E[:2*self.lat_points, 2*self.lat_points:]
            Q = S @ Phi.T

            # Numerical symmetrization
            Q = (Q + Q.T) / 2

            # Generate Gaussian noise with covariance Q
            eigenvalues, eigenvectors = np.linalg.eigh(Q)

            Q_sqrt = eigenvectors @ np.diag(
                np.sqrt(np.maximum(eigenvalues, 0))
            )

            eta = Q_sqrt @ np.random.normal(size=2*self.lat_points)

            # 8. Build initial state
            Y = np.concatenate([self.pos, self.vel])

            # 9. Exact stochastic update
            Y_new = Phi @ Y + eta

            # 10. Extract position and velocity
            self.pos = Y_new[:self.lat_points]
            self.vel = Y_new[self.lat_points:]

            t += dt
