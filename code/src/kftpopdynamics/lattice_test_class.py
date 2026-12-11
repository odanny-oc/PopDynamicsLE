from typing import Callable
import matplotlib.pyplot as plt
import numpy as np
import scipy
from kftpopdynamics.lattice_class import Lattice_site
from matplotlib.animation import FuncAnimation
import scipy.linalg
from scipy.linalg import expm


class Test_Lattice(Lattice_site):


    def _mul_evolve(self, pos: np.ndarray, time: float, dt: float, noise: np.ndarray):

        """
        Evolve scheme not tied to lattice state. Evolves every field at once with matrix equation
        -----------------------------------------------
            X'' = - A^2 X - A Gamma X' + A Sigma(t)  
        -----------------------------------------------
        with the Euler semi-implicit method.
        
        pos: np.ndarray     Initial condition of the lattice
        time: float         Time to evolve to.
        dt: float           Time step to evolve in.
        noise: np.ndarray   Noise for each time step 

        """


        steps = int(time / dt)

        # Noise amplitude based on <sigma sigma> = 2T delta(t-t')
        noise_amp = np.sqrt(2 * self.noise * dt)

        vel = np.zeros_like(pos)

        time_series = [pos]


        # Evolution loop
        for i in range(steps):

            force = (
                -self.M2 @ pos 
                - self.M @ (self.diss * vel)
                
            )

            vel += force * dt + self.M @ (noise_amp * noise[i])
            pos += vel * dt
            time_series.append(pos.copy())

        return time_series



    def _mul_animations(
        self, time: float = 10, dt: float | np.ndarray = 0.01, method: Callable | None = None, return_sim = False
        ):
        """
        Animate multiple lattice position with different dt
        """

        # If dt is an array creates sim number
        if type(dt) == np.ndarray:
            sim_number = len(dt)

        else:
            sim_number = 1
            dt = [dt]


        # Find max dt to animate each system together and min dt to create noise matrix
        max_dt = dt.max()
        min_dt = dt.min()

        # Animate in largest number of timestep to evolve all the systems together
        steps = int(time/max_dt)

        # Create same initial position for all dts to be tested
        sims = [self.pos.copy() for _ in dt]

        # Initialise lists for simulation

        sim_final = []
        sim_times = []
        sim_sums = []

        # Initialise lists for animations

        ims = []
        axs = []
        lines =[]

        # Construct noise matrix of the size of the largest step size (smallest dt) to be sampled at different rates for each dt
        noise = np.random.normal(size=(int(time / min_dt), self.lat_points))
        
        method = method if method is not None else self._mul_evolve

        # Figure, rows and size
        fig, axes = plt.subplots(nrows = sim_number, ncols = 2, figsize = (10, 5 * sim_number), squeeze=False)


        # Simulation Loop
        for i, (sim, time_step) in enumerate(zip(sims, dt)):

            # Set which plot to draw on
            ax_lat, ax_sum = axes[i, 0], axes[i, 1]

            ax_lat.set_title(f"{self.lat_points} Sites, Time = {time}, Time step = {time_step}")
            ax_sum.set_title(f"{self.lat_points} Sites, Time = {time}, Time step = {time_step}")

            im = ax_lat.imshow(abs(sim).reshape(self.lat_size, self.lat_size), origin='lower')
            cbar = fig.colorbar(im, ax=ax_lat, label="X")
            ax_lat.set_ylabel("Y")
            

            # Evolve system, noise sliced to number of steps
            sim_f = method(sim, time, time_step, noise[::int(time_step / min_dt)])


            # Track the sum of X over time
            times = np.arange(len(sim_f)) * time_step
            sums = [abs(i).sum() for i in sim_f]
            (line,) = ax_sum.plot(times[0], sums[0])

            # Plot settings
            ax_sum.set_xlim(0, time)
            ax_sum.set_ylim(0, 1.5 * sums[0])

            ax_sum.set_xlabel('t')
            ax_sum.set_ylabel(r"$\sum_i |X_i|$")
            ax_sum.set_title("Sum evolution")
            ax_sum.grid(True)
            

            # Append everything to respective lists
            sim_final.append(sim_f); ims.append(im); axs.append((ax_lat, ax_sum)); lines.append(line); sim_times.append(times); sim_sums.append(sums)
            

        def update_data(frame, method: Callable = method):
            # Slices each list to time step based on the frame
            for sim, im, ax, line, sums, times, time_step in zip(sim_final, ims, axs, lines, sim_sums, sim_times, dt):
                index = frame * int(max_dt / time_step)
                im.set_data(abs(sim[index]).reshape(self.lat_size, self.lat_size))
                im.autoscale()
                ax[0].set_xlabel(r"$\sum_i |X_i| = $" + f"{abs(sim[index]).sum():.2f}")

                line.set_data(times[:index], sums[:index])
        
            return ims, lines


        ani = FuncAnimation(
            fig=fig,
            func=update_data,
            frames=steps,
            interval=40,
        )


        if return_sim:
            return fig, ani, sim_final


        else:
            return fig, ani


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
        ax_sum.set_ylim(0, 1.5 * sums[0])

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
            dv = np.sqrt(2 * self.noise * dt) * np.random.normal(size=self.lat_points) # Add stochastic noise
            self.vel += dv
            self.pos = Y_tdt[0] + dv * dt

    def max_average(self, time: float, index: int = -1) -> np.ndarray :
        """
        Take the lattice_site class and computes ndarray of the average of the field at each lattice point
        """
        L = self.lat_size
        dt = self.dt
        time_series = abs(np.asarray(self.time_series)) #shape = (time/dt, L*L)
        
        lat_points_average = time_series[:index].sum(axis=0)
        
        #print(time_series_3D[].shape)
        
        return lat_points_average.reshape(L, L)
    
    def evolution_lattice_points(self, time: float) -> None :
        """
        Take the lattice_site class and computes ndarray of each lattice point evolution over time
        """
        L = self.lat_size
        dt = self.dt
        time_series = abs(np.asarray(self.time_series)) #shape = (time/dt, L*L)
        time_series = time_series[1:]
        times = np.arange(time/dt) * dt
    
        fig, ax = plt.subplots(figsize = [12,6])
        for i in range (L**2):
            lat_point_evolution = time_series[:,i]
            
            ax.plot(times, lat_point_evolution)
        ax.set_xlabel('t')
        ax.set_ylabel('lattice points evolution')
        ax.set_title('lattice points evolution')
        ax.grid(True, ls="--", lw=1.2)
        plt.show()
    
    def gaussian_init(L, x0=None, y0=None, sigma=2.0, amplitude=1.0):
        """
        Gaussian 2D on a lattice L x L.
        (x0, y0) : center
        sigma    : width
        """
        x0 = (L - 1) / 2 if x0 is None else x0
        y0 = (L - 1) / 2 if y0 is None else y0
    
        x = np.arange(L)
        X, Y = np.meshgrid(x, x)          # X[i, j] = j, Y[i, j] = i
    
        return amplitude * np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))
    
    def temporal_max_average(lattice : Lattice_site, time: float) -> np.ndarray :
        """
        Take the lattice_site class and computes ndarray of the average of the field at each lattice point
        """
        L = lattice.lat_size
        dt = lattice.dt
        time_series = abs(np.asarray(lattice.time_series)) #shape = (time/dt, L*L)
        
        lat_points_temporal_average = np.asarray([max_average(lattice, time, index = i) 
                                                  for i in range (1, len(time_series))])
        
        #print(time_series_3D[].shape)
        
        return lat_points_temporal_average
    
    def _field_distribution_1D (lattice : Lattice_site, time: float, level: int) -> np.ndarray :
        """
        investigate the distribution in 1D at a certain level of the lattice, vertically or horizontally
        """
        L = lattice.lat_size
        dt = lattice.dt
        time_series = abs(np.asarray(lattice.time_series))
        pos_1D_vertical = []
        pos_1D_horizontal = []
        for pos_2D in time_series :
            pos_2D = pos_2D.reshape(L,L)
            pos_1D_horizontal.append(pos_2D[level])
            pos_1D_vertical.append(pos_2D.T[level])
        return pos_1D_horizontal, pos_1D_vertical
