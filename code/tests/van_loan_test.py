import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from kftpopdynamics.lattice_class import Lattice_site
from kftpopdynamics.test_functions import gaussian_wave_2D
from matplotlib.lines import Line2D



plt.style.use("../plot_style.mplstyle")


def check_one_step_noise_statistics(
        lattice : Lattice_site, dt: float, n_samples=50_000
):
    """
    Evolve intial state by dt for multiple pulls to calclate covariance. Should converge to Q
    """

    lattice.dt = dt
    lattice._build_exact_matrix()
    Phi, Q = lattice.Phi, lattice.covariance
    states = []

    initial_pos = lattice.pos.copy()
    initial_vel = lattice.vel.copy()
    initial_state = np.concatenate([initial_pos, initial_vel])

    expected_mean = Phi @ initial_state


    for i in range(n_samples):
        lattice.evolve_exact_with_noise(dt, dt)
        states.append(np.concatenate([lattice.pos, lattice.vel]))
        lattice.pos = initial_pos.copy()
        lattice.vel = initial_vel.copy()

    states = np.array(states)
    residuals = states - expected_mean

    measured_mean = residuals.mean(axis=0)
    centered = residuals - measured_mean
    measured_cov = centered.T @ centered / (n_samples - 1)

    q_diag = np.maximum(np.diag(Q), 0)
    mean_tolerance = 6 * np.sqrt(q_diag / n_samples) + 1e-12
    cov_standard_error = np.sqrt(
        (np.outer(q_diag, q_diag) + Q**2) / (n_samples - 1)
    )
    cov_tolerance = 6 * cov_standard_error + 1e-12

    np.testing.assert_array_less(np.abs(measured_mean), mean_tolerance)
    np.testing.assert_array_less(np.abs(measured_cov - Q), cov_tolerance)
    return (measured_cov , Q), (measured_mean, expected_mean)

# Number ** of lattice sites, must be a square number
L = 10
n = L**2
J = 0.5
mu = -2.0
energy0 = 0
gamma = 0.01
noise_amp = 0.01

seed = 42

# Initial random field configurations
# X = np.random.default_rng().uniform(-1, 1, size=n)
X = gaussian_wave_2D(L).flatten()

V = np.zeros_like(X)

energy = energy0 * np.random.default_rng().random(n)

diss = gamma * np.random.default_rng(seed).random(n)

lattice = Lattice_site(positions=X, velocities=V, energy=energy, chemical_pot= mu, hop=J, dissapation=diss, noise= noise_amp, seed =1)


dt = 0.1
n_samples = 10000
covariance_check, mean_check = check_one_step_noise_statistics(lattice, dt = dt, n_samples = n_samples)

fig = plt.figure(figsize=(12, 8), constrained_layout=True)
gs = fig.add_gridspec(2, 4)

ax = [
    fig.add_subplot(gs[0, :2]),
    fig.add_subplot(gs[0, 2:]),
    fig.add_subplot(gs[1, 1:3]),
]

matrices = [
    covariance_check[0][100:, 100:],
    covariance_check[1][100:, 100:],
    abs(covariance_check[0] - covariance_check[1])[100:, 100:],
]

vmin = min(matrix.min() for matrix in matrices)
vmax = max(matrix.max() for matrix in matrices)

images = [
    a.imshow(matrix, origin="lower", vmin=vmin, vmax=vmax)
    for a, matrix in zip(ax, matrices)
]

ax[0].set_title("Numerically Calculated Covariance Matrix")
ax[1].set_title("Exact Covariance Matrix")
ax[2].set_title("Absolute Difference")

ax[0].legend(
    handles=[
        Line2D(
            [],
            [],
            linestyle="none",
            label=f"dt = {dt}\nNumber of samples = {n_samples}",
        )
    ]
)

for a in ax:
    a.set_xlabel(r"$V_i$ Lattice size 10 $\times$ 10")
    a.set_ylabel(r"$V_j$")

fig.colorbar(images[0], ax=ax, label="Covariance", shrink=0.6)
plt.savefig("../../report/images/van_loan_covariance.svg")
