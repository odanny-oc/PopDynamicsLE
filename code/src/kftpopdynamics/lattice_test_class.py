import numpy as np
from kftpopdynamics.lattice_class import Lattice_site


class Test_Lattice(Lattice_site):

    def __init__(self, base: Lattice_site, extra=None):
            super().__init__(base.x, y=base.y)
            self.extra = extra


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
        
        N = self.lat_points
        A = -self.hop - np.eye(N) @ self.energy
        zero_matrix = np.zeros_like(A)
        M = np.block([[zero_matrix, np.eye(N)], # Build the matrix
                      [-A**2, -A @ self.diss]])
        exp_dt = expm(M * dt) # Derive the exponential of the matrix
        steps = int(time / dt)
        
        for n in range (steps):
            
            Y_t = np.concatenate([self.pos, self.vel])
            Y_tdt = exp_dt @ Y_t
            Y_tdt = np.reshape(Y_tdt, (2,N))
            self.vel = Y_tdt[1]
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(N) # Add stochastic noise
            self.pos += self.vel * dt



    def evolve_exact_corrected_byAI(self, time: float, dt: float = 0.01):

        """
        Exact time evolution of the linear Langevin equation:

            dX = V dt
            dV = (-A² X - A @ diss @ V) dt + sqrt(2D) dW

        The stochastic evolution is integrated exactly over each
        time step using the Van Loan method.
        """

        N = self.lat_points

        # 1. Construct matrix A
        A = -self.hop - np.diag(self.energy)

        # 2. Construct dynamical matrix M
        I = np.eye(N)
        Z = np.zeros((N, N))

        M = np.block([
            [Z, I],
            [-A @ A, -A @ self.diss]
        ])

        # 3. Noise matrix G
        D = self.noise
        G = np.vstack([
            Z,
            np.sqrt(2 * D) * I
        ])

        # 4. Covariance matrix for the continuous noise
        C = G @ G.T

        # 5. Time evolution
        t = 0.0

        while t < time:

            # 6. Matrix exponential
            B = np.block([
                [M, C],
                [Z, -M.T]
            ])

            E = expm(B * dt)

            # Transition matrix
            Phi = E[:2*N, :2*N]

            # Covariance of integrated noise
            S = E[:2*N, 2*N:]
            Q = S @ Phi.T

            # Numerical symmetrization
            Q = (Q + Q.T) / 2

            # 7. Generate Gaussian noise with covariance Q
            eigenvalues, eigenvectors = np.linalg.eigh(Q)

            Q_sqrt = eigenvectors @ np.diag(
                np.sqrt(np.maximum(eigenvalues, 0))
            )

            eta = Q_sqrt @ np.random.normal(size=2*N)

            # 8. Build initial state
            Y = np.concatenate([self.pos, self.vel])

            # 9. Exact stochastic update
            Y_new = Phi @ Y + eta

            # 10. Extract position and velocity
            self.pos = Y_new[:N]
            self.vel = Y_new[N:]

            t += dt

