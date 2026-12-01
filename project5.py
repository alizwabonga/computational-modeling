# PROJECT 5: Finite-Difference Schemes for the Advection Equation
import numpy as np 
import matplotlib.pyplot as plt 
import time

from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu
from matplotlib.animation import FuncAnimation, PillowWriter

#================================= PART A ============================================
# INITIAL CONDITIONS =================================================================

def gaussian(x):
    sigma = 0.03
    return np.exp(-(x - 0.3)**2 / (2 * sigma**2))

def square_pulse(x):
    return np.where((x > 0.2) & (x < 0.4), 1.0, 0.0)

def sine_wave(x):
    return np.sin(2 * np.pi * x)

# EXPLICIT SCHEMES ==================================================================
# 1. Forward Time, Central Space
def ftcs_step(u, C):
    return u - (C / 2) * (np.roll(u, -1) - np.roll(u, 1))

# 2. Upwwind Scheme
def upwind_step(u, C):
    return u - C * (u - np.roll(u, 1))

# 3. Lax-Freidrichs Scheme
def lax_step(u, C):
    return (
        0.5 * (np.roll(u, -1) + np.roll(u, 1))
        - (C / 2) * (np.roll(u, -1) - np.roll(u, 1))
    )

# IMPLICIT SCHEME (BTCS) ==========================================================
def create_btcs_solver(N, C):
    # construct an empty sparse matrix
    A = lil_matrix((N, N))

    # main diagonal
    A.setdiag(np.ones(N), k=0)

    # lower diagonal
    A.setdiag(-C / 2 * np.ones(N - 1), k=-1)

    # upper diagonal
    A.setdiag(C / 2 * np.ones(N - 1), k=1)

    # periodic boundary conditions
    A[0, N - 1] = -C / 2
    A[N -1, 0] = C / 2

    # convert to CSC format
    A = A.tocsc()
    lu = splu(A)

    return lu
def btcs_step(u, lu):
    return lu.solve(u)

# EXACT SOLUTION =================================================================
def exact_solution(x, t, initial_condition, c=1.0):
    x_shifted = (x - c * t) % 1.0

    return initial_condition(x_shifted)

# SIMULATION DRIVER ==============================================================
def simulate(initial_condition, N, C, T, scheme, c=1.0):
    # spatial grid
    dx = 1.0 / N 
    x = np.arange(N) * dx

    # time step
    dt = C * dx / c 

    # number of complete time steps
    n_steps = int(round(T / dt))

    # actual final time
    actual_T = n_steps * dt

    # initial numerical solution
    u = initial_condition(x)

    # prepare the BTCS solver only once
    if scheme == "btcs":
        lu = create_btcs_solver(N, C)

    # time-stepping loop
    for n in range(n_steps):
        if scheme == "ftcs":
            u = ftcs_step(u, C)
        elif scheme == "upwind":
            u = upwind_step(u, C)
        elif scheme == "lax":
            u = lax_step(u, C)
        elif scheme == "btcs":
            u = btcs_step(u, lu)
        else:
            raise ValueError("Unknown numerical scheme")
    return x, u, actual_T 

# ========================================== VALIDATION TESTS =============================================
N = 200
x = np.arange(N) / N 

plt.figure(figsize=(9, 5))

plt.plot(x, gaussian(x), label="Gaussian")
plt.plot(x, square_pulse(x), label="Square pulse")
plt.plot(x, sine_wave(x), label="Sine wave")

plt.xlabel("x")
plt.ylabel("u(x, 0)")
plt.title("Initial Conditions")
plt.legend()
plt.grid()
plt.show()

def test_mass_conservation():
    N = 200
    C = 0.5
    T = 0.3

    schemes = ["ftcs", "upwind", "lax", "btcs"]
    x = np.arange(N) / N 
    u0 = square_pulse(x)

    initial_mass = np.sum(u0) / N
    for scheme in schemes:
        x, u, actual_T = simulate(
            square_pulse, N, C, T, scheme
        )
        final_mass = np.sum(u) / N
        print(
            scheme, 
            "Initial mass:", initial_mass,
            "Final mass:", final_mass,
            "Difference:", abs(final_mass - initial_mass)
        )

test_mass_conservation()

def test_upwind_C1():
    N = 200
    x = np.arange(N) / N 
    u = square_pulse(x)

    numerical = upwind_step(u, 1.0)
    expected = np.roll(u, 1)

    error = np.max(np.abs(numerical - expected))
    print("Upwind C=1 error:", error)
    assert error < 1e-12

test_upwind_C1()

def test_btcs_matrix():
    N = 10
    C = 0.5

    lu = create_btcs_solver(N, C)

    # test solution of A*u_new = u_old using corresponding sparse matrix
    A = lil_matrix((N, N))

    A.setdiag(np.ones(N), k=0)
    A.setdiag(-C / 2 * np.ones(N - 1), k=-1)
    A.setdiag(C / 2 * np.ones(N -1), k=1)
    
    # periodic boundary conditions
    A[0, N -1] = -C / 2
    A[N -1, 0] = C / 2

    A = A.tocsc()
    u_old = np.random.default_rng(42).random(N)
    u_new = lu.solve(u_old)
    error = np.max(np.abs(A @ u_new - u_old))
    print("BTCS linear system error:", error)
    assert error < 1e-12

test_btcs_matrix()

# =================================================== PART B ===========================================================
# B.1. FTCS ============================================================================================================
# analysis function

def ftcs_analysis(initial_condition, N, C, T, snapshot_times=None):
    # spatial grid
    dx = 1.0 / N 
    x = np.arange(N) * dx

    # time step
    dt = C * dx

    # number of time steps
    n_steps = int(round(T / dt))

    # actual final time
    actual_T = n_steps * dt

    # initial condition
    u = initial_condition(x)

    # store maximum absolute values
    max_values = [np.max(np.abs(u))]
    times =[0.0]

    # determine which time steps correspond to snapshots
    snapshots = {}

    if snapshot_times is not None:
        for target_time in snapshot_times:
            if np.isclose(target_time, 0.0):
                snapshots[target_time] = u.copy()

    for n in range(n_steps):
        u = ftcs_step(u, C)
        current_time = (n + 1) * dt

        times.append(current_time)
        max_values.append(np.max(np.abs(u)))

        if snapshot_times is not None:
            for target_time in snapshot_times:
                if np.isclose(current_time, target_time):
                    snapshots[target_time] = u.copy()

    return x, np.array(times), np.array(max_values), snapshots

# FTCS solution profiles
N = 200
C = 0.5

x, times, max_values, snapshots = ftcs_analysis(
    square_pulse,
    N,
    C,
    T=0.06,
    snapshot_times=[0.0, 0.03, 0.06]
)
plt.figure(figsize=(10, 6))

for t in [0.0, 0.03, 0.06]:
    plt.plot(x, snapshots[t], label=f"t = {t:.2f}")

plt.xlabel("x")
plt.ylabel("u(x, t)")
plt.title("FTCS: Square Pulse at Different Times (C = 0.5)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# FTCS: Maximum amplitude and stability analysis
N = 200
T = 0.3

# run FTCS with C = 0.5
x, times_05, max_05, _ = ftcs_analysis(
    square_pulse,
    N,
    C=0.5,
    T=T
)
# run FTCS with C = 0.1
x, times_01, max_01, _ = ftcs_analysis(
    square_pulse,
    N,
    C=0.1,
    T=T
)

# plot maximum absolute solution values
plt.figure(figsize=(10, 6))

plt.semilogy(
    times_05,
    max_05,
    label="C = 0.5"
)
plt.semilogy(
    times_01,
    max_01,
    label="C = 0.1"
)

plt.xlabel("Time (t)")
plt.ylabel(r"$\max_j |u_j^n|$")
plt.title("FTCS Instability for Dfferent Courant Numbers")
plt.legend()
plt.grid(True, which="both")
plt.tight_layout()
plt.show()

# B.2. STABLE SCHEMES AFTER ONE PERIOD ===========================================================================
# Compare numerical solutions with the exact solution
def plot_one_period_comparison(scheme, courant_numbers, scheme_name):
    N = 200
    T = 1.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for i, C in enumerate(courant_numbers):
        # run numerical simulation
        x, u, actual_T = simulate(
            square_pulse,
            N,
            C,
            T,
            scheme
        )
        # calculate exact solution at actual final time
        u_exact = exact_solution(x, actual_T, square_pulse)

        # plot numerical and exact solutions
        axes[i].plot(x, u, label="Numerical solution")
        axes[i].step(
            x,
            u_exact,
            where="post",
            linestyle="--",
            label="Exact solution"
        )
        axes[i].set_xlabel("x")
        axes[i].set_ylabel("u(x, t)")
        axes[i].set_title(
            f"{scheme_name}: C = {C}, t = {actual_T:.4f}"
        )
        axes[i].legend()
        axes[i].grid(True)
    
    plt.tight_layout()
    plt.show()

# Upwind Scheme
upwind_C_values = [0.25, 0.5, 1.0, 1.05]

plot_one_period_comparison(
    "upwind",
    upwind_C_values,
    "Upwind"
)

# Lax-Freidrichs Scheme
lax_C_values = [0.25, 0.5, 1.0, 1.05]

plot_one_period_comparison(
    "lax", 
    lax_C_values,
    "Lax-Freiderichs"
)

# BTCS implicit scheme
btcs_C_values = [0.5, 1.0, 2.0, 5.0]

plot_one_period_comparison(
    "btcs",
    btcs_C_values,
    "BTCS"
)

# B.3. COMPARISON OF NUMERICAL SCHEMES =========================================================================
# 3.1 Function to compare the three schemes

def plot_scheme_comparison(initial_condition, condition_name):
    N = 200
    C = 0.5
    T = 1.0

    schemes = ["upwind", "lax", "btcs"]
    scheme_names = ["Upwind", "Lax-Freidrichs", "BTCS"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i in range(len(schemes)):
        # run numerical simulation
        x, u, actual_T = simulate(
            initial_condition,
            N,
            C,
            T,
            schemes[i]
        )
        # calculate exact solution
        u_exact = exact_solution(
            x,
            actual_T,
            initial_condition
        )
        # plot numerical solution
        axes[i].plot(
            x,
            u,
            label="Numerical solution"
        )
        # plot exact solution
        if initial_condition is square_pulse:
            axes[i].step(
                x,
                u_exact,
                where="post",
                linestyle="--",
                label="Exact solution"
            )
        else:
            axes[i].plot(
                x,
                u_exact,
                linestyle="--",
                label="Exact solution"
            )
        axes[i].set_xlabel("x")
        axes[i].set_ylabel("u(x, t)")
        axes[i].set_title(scheme_names[i])
        axes[i].legend()
        axes[i].grid(True)
    fig.suptitle(
        f"{condition_name}: Scheme Comparison (N = 200, C = 0.5)"
    )
    plt.tight_layout()
    plt.show()

# 3.2. Gaussian Initial Condition
plot_scheme_comparison(
    gaussian,
    "Gaussian Initial Condition"
)

# 3.3. Square-Pulse Initial Consition
plot_scheme_comparison(
    square_pulse,
    "Square-Pulse Initial Comparison"
)

# ================================================== PART C =========================================================
# C.1. EXACTNESS AT C = 1 ===========================================================================================

print("\nPART C1: EXACTNESS AT C = 1")
N = 200
C = 1.0
T = 1.0

for scheme in ["upwind", "lax"]:
    x, u_num, actual_T = simulate(
        square_pulse, N, C, T, scheme 
    )
    u_exact = exact_solution(x, actual_T, square_pulse)
    error = np.max(np.abs(u_num - u_exact))
    print(f"{scheme}: Maximum error = {error:.6e}")

# C.2. CONSERVATION ==================================================================================================

print("\nPART C2: CONSERVATION TEST")
N = 200
C = 0.5
dx = 1.0 / N 
u_initial = square_pulse(np.arange(N) * dx)

schemes = ["ftcs", "upwind", "lax", "btcs"]


for scheme in schemes:
    # start with same initial condition
    u = u_initial.copy()
    # create BTCS solver once
    if scheme == "btcs":
        lu = create_btcs_solver(N, C)
    # advance solution for 10 time steps
    for n in range(10):
        if scheme == "ftcs":
            u = ftcs_step(u, C)
        elif scheme == "upwind":
            u = upwind_step(u, C)
        elif scheme == "lax":
            u = lax_step(u, C)
        elif scheme  == "btcs":
            u = btcs_step(u, lu)
    # calculate intial and final sums
    initial_sum = np.sum(u_initial)
    final_sum = np.sum(u)

    difference = abs(final_sum - initial_sum)
    
    print(
        f"{scheme}: Initial sum = {initial_sum:.15f}"
        f"Final sum = {final_sum:.15f}"
        f"Difference = {difference:.6e}"
    )

# C.3. CONVERGENCE ===============================================================================================

print("\nPART C3: CONVERGENCE STUDY")

C = 0.5
T = 1.0
grid_sizes = [100, 200, 400, 800, 1600]

schemes = ["ftcs", "upwind", "lax", "btcs"]
errors = {scheme: [] for scheme in schemes}
dx_values = []

# calculate maximum error for each grid size
for N in grid_sizes:
    dx = 1.0 / N 
    dx_values.append(dx)

    print(f"\nGrid size N = {N}")

    for scheme in schemes:
        x, u_num, actual_T = simulate(
            sine_wave, N, C, T, scheme 
        )
        u_exact = exact_solution(x, actual_T, sine_wave)
        max_error = np.max(np.abs(u_num - u_exact))
        errors[scheme].append(max_error)

        print(f"{scheme}: Maximum error = {max_error:.6e}")
# estimate convergence order for each scheme
print("\nESTIMATED CONVERGENCE ORDERES")
for scheme in schemes:
    slope, intercept = np.polyfit(
        np.log(dx_values),
        np.log(errors[scheme]),
        1
    )
    print(f"{scheme}: Order = {slope:.4f}")
# plot error against grid spacing
plt.figure(figsize=(8, 6))

for scheme in schemes:
    plt.loglog(
        dx_values,
        errors[scheme],
        marker="o",
        label=scheme
    )
plt.xlabel("Grid spacing (dx)")
plt.ylabel("Maximum error")
plt.title("Convergence Study: Advection Equation")
plt.legend()
plt.grid(True, which="both")
plt.show()

# C.4. LINEAR SOLVER ====================================================================================================

print("\nPART C4: LINEAR SOLVER")

C = 0.5

# construct and print the BTCS matrix for N = 6
N = 6
A = np.zeros((N, N))

for j in range(N):
    A[j, j] = 1.0
    A[j, (j - 1) % N] = -C / 2
    A[j, (j + 1) % N] = C / 2

print("\nBTCS MATRIX (N = 6)")
print(A)

# verify the residual
u_old = sine_wave(np.arange(N) / N)
lu = create_btcs_solver(N, C)
u_new = btcs_step(u_old, lu)

residual = np.linalg.norm(A @ u_new - u_old)

print("\nRESIDUAL TEST")
print(f"Residual norm = {residual:.6e}")

# compare sparse and dense solutions
u_dense = np.linalg.solve(A, u_old)
diffrenece = np.max(np.abs(u_new - u_dense))

print("\nSPARSE VS DENSE SOLUTION")
print(f"Maximum difference = {difference:.6e}")

# compare execution times
print("\nEXECUTION TIME COMPARISON")

for N in [500, 4000]:
    dx = 1.0 / N 
    u = sine_wave(np.arange(N) * dx)
    # sparse solver: matrix construction, factorisation and solution
    start = time.perf_counter()

    lu = create_btcs_solver(N, C)
    u_sparse = lu.solve(u)

    sparse_time = time.perf_counter() - start

    # dense solver: matrix construction and solution
    start = time.perf_counter()

    A_dense = np.zeros((N, N))
    np.fill_diagonal(A_dense, 1.0)

    A_dense[np.arange(1, N), np.arange(N - 1)] = -C / 2
    A_dense[np.arange(N - 1), np.arange(1, N)] = C / 2

    A_dense[0, N - 1] = -C / 2
    A_dense[N - 1, 0] = C / 2

    u_dense = np.linalg.solve(A_dense, u)
    dense_time = time.perf_counter() - start 

    print(f"\nN = {N}")
    print(f"Sparse solver time: {sparse_time:.6f} seconds")
    print(f"Dense solver time: {dense_time:.6f} seconds")
    print(
        f"Maximum solution difference: "
        f"{np.max(np.abs(u_sparse - u_dense)):.6e}")

# C.5: NO NEW EXTREMA ======================================================================================================

print("\nPART C5: NO NEW EXTREMA")

N = 200
T = 1.0

courant_numbers = [0.25, 0.5, 1.0]
schemes = ["upwind", "lax", "btcs"]

# initial square pulse
x = np.arange(N) / N 
u_initial = square_pulse(x)

initial_min = np.min(u_initial)
initial_max = np.max(u_initial)

print(f"Initial minimum = {initial_min:.6f}")
print(f"Initial maximum = {initial_max:.6f}")

for C in courant_numbers:
    dx = 1.0 / N 
    dt = C * dx
    n_steps = int(round(1.0 / dt))

    print(f"\nCourant number C = {C}")

    for scheme in schemes:
        u = u_initial.copy()
        if scheme == "btcs":
            lu = create_btcs_solver(N, C)
        min_overall = np.min(u)
        max_overall = np.max(u)

        for n in range(n_steps):
            if scheme == "upwind":
                u = upwind_step(u, C)
            elif scheme == "lax":
                u = lax_step(u, C)
            elif scheme == "btcs":
                u = btcs_step(u, lu)

            min_overall = min(min_overall, np.min(u))
            max_overall = max(max_overall, np.max(u))

        no_new_extrema = (
            min_overall >= -1e-10
            and max_overall <= 1.0 + 1e-10
        )
        print(
            f"{scheme}: Minimum = {min_overall:.6f}, "
            f"Maximum = {max_overall:.6f}, "
            f"No new extrema = {no_new_extrema}"
        )

# ==================================================== PART D =============================================================
# D1. Theoretical Numerical Diffusion Coefficients

def theoretical_diffusion(C, N, c=1.0):
    dx = 1.0 / N 

    D_upwind = (c * dx / 2) * (1 - C)
    D_lax = (c * dx / (2 * C)) * (1 - C**2)
    D_btcs = (c * dx / 2) * C 
    D_ftcs = -(c * dx / 2) * C 

    return {
        "FTCS": D_ftcs,
        "Upwind": D_upwind,
        "Lax": D_lax,
        "BTCS": D_btcs
    }
print("\nPART D1: THEORETICAL NUMERICAL DIFFUSION")
N = 400
C = 0.5

diffusion_values = theoretical_diffusion(C, N)

print(f"Grid points: N = {N}")
print(f"Courant number: C = {C}")
print("\nTheoretical diffusion coefficients:")

for scheme, D in diffusion_values.items():
    print(f"{scheme}: D = {D:.6e}")

# D2. Measuring Numerical Diffusion

print("\nPART D2: MEASURING NUMERICAL DIFFUSION")   

# calculate the centre and variance using the first two moments
def calculate_gaussian_moments(x, u, reference_center):
    # periodic distance from the reference centre
    d = ((x - reference_center + 0.5) % 1.0) - 0.5

    # Zeroth moment: total mass
    mass = np.sum(u)

    # First moment: mean displacement from reference centre
    mean_offset = np.sum(u * d) / mass

    # Centre of the numerical solution
    center = (reference_center + mean_offset) % 1.0

    # Second central moment: variance
    variance = np.sum(u * (d - mean_offset)**2) / mass

    return center, variance

# Set simulation parameters
N = 400
T = 0.5
c = 1.0
x0 = 0.3

C_values = np.arange(0.1, 1.01, 0.1)
schemes = ["ftcs", "upwind", "lax", "btcs"]

measured_diffusion = {
    scheme: [] for scheme in schemes
}

# Calculate the initial Gaussian variance
dx = 1.0 / N 
x = np.arange(N) * dx

u_initial = gaussian(x)

initial_center, initial_variance = calculate_gaussian_moments(
    x, u_initial, x0
)
print(f"Grid points: N = {N}")
print(f"Target final time: T - {T}")
print(f"Initial Gaussian centre: {initial_center:.6f}")
print(f"Initial Gaussian variance: {initial_variance:.8e}")

# Simulate each scheme for every Courant number
for C in C_values:
    print(f"\nCourant number C = {C:.1f}")

    for scheme in schemes:
        # run simulation
        with np.errstate(over="ignore", invalid="ignore"):
            x, u_final, actual_T = simulate(
                gaussian, N, C, T, scheme, c
            )
            # exact centre after advection
            exact_center = (x0 + c * actual_T) % 1.0
            # calculate final moments
            final_center, final_variance = calculate_gaussian_moments(
                x, u_final, exact_center
            )
            # x=calculate measured diffusion coefficient
            if np.isfinite(final_variance):
                D_measured = (
                    final_variance - initial_variance
                ) / (2 * actual_T)
            else:
                D_measured = np.nan 
        measured_diffusion[scheme].append(D_measured)
        print(
            f"{scheme.upper():6s}: "
            f"D measured = {D_measured:.6e}"
        )

# Convert results into NumPy arrays for Part D3
for scheme in schemes:
    measured_diffusion[scheme] = np.array(
        measured_diffusion[scheme]
    )

# D3: Plotting Measured Versus Theoretical Diffusion
print("\nPART D3: COMPARISON OF MEASURED AND THEORETICAL DIFFUSION")

# calculate theoretical values for all Courant numbers
dx = 1.0 / N 

theoretical_values = {
    "ftcs": -(c * dx / 2) * C_values,
    "upwind": (c * dx / 2) * (1 - C_values),
    "lax": (c * dx / (2 * C_values)) * (1 - C_values**2),
    "btcs": (c * dx / 2) * C_values
}
# check array dimensions
print("\nChecking D3 array dimensions:")
print("C_values:", C_values.shape)

for scheme in schemes:
    print(
        scheme,
        "measured:", measured_diffusion[scheme].shape,
        "theoretical:", theoretical_values[scheme].shape
    )

scheme_labels = {
    "ftcs": "FTCS",
    "upwind": "Upwind",
    "lax": "Lax",
    "btcs": "BTCS"
}
# create four comparsion plots
fig, axes, = plt.subplots(2, 2, figsize=(12, 9))
for ax, scheme in zip(axes.flat, schemes):
    # measured diffusion
    ax.plot(
        C_values,
        measured_diffusion[scheme],
        "o-",
        label="Measured"
    )
    # theoretical diffusion
    ax.plot(
        C_values,
        theoretical_values[scheme],
        "s--",
        label="Theoretical"
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{scheme_labels[scheme]} Scheme")
    ax.set_xlabel("Courant number (C)")
    ax.set_ylabel("Diffusion coefficient (D)")

    ax.legend()
    ax.grid(True, alpha=0.3)

    # FTCS instability creates very large negative values
    # A symmetric logarithmic scale allows us to see,
    # both the theoretical curve and the unstabel measurements
    if scheme == "ftcs":
        ax.set_yscale("symlog", linthresh=1e-4)
    
plt.suptitle(
    "Measured vs Theoretical Numerical Diffusion",
    fontsize=14
)
plt.tight_layout()
plt.show()

# ================================================== ANIMATION ===========================================================
print("\nOPTIONAL: ANIMATION OF ADVECTION SCHEMES")

# 1. Animation Parameters =============================================================================================
anim_N = 200
anim_C = 0.5
anim_c = 1.0
anim_T = 1.0

anim_dx = 1.0 / anim_N
anim_dt = anim_C * anim_dx / anim_c 
anim_steps = int(round(anim_T / anim_dt))

anim_x = np.arange(anim_N) * anim_dx
anim_initial = square_pulse(anim_x)

# store a frame every four time steps
frame_stride = 4

# 2. Initialise All Four Numerical Schemes ============================================================================
anim_schemes = ["ftcs", "upwind", "lax", "btcs"]
anim_u = {
    scheme: anim_initial.copy()
    for scheme in anim_schemes 
}
# factorise the BTCS matrix once
anim_lu = create_btcs_solver(anim_N, anim_C)

# 3. Store The Solution At Each Animation Frame =======================================================================
anim_states = {
    scheme: [anim_u[scheme].copy()]
    for scheme in anim_schemes 
}
anim_exact = [
    exact_solution(anim_x, 0.0, square_pulse, anim_c)
]
anim_times = [0.0]

# 4. Advance All Schemes Through Time ================================================================================
for n in range(1, anim_steps + 1):

    anim_u["ftcs"] = ftcs_step(
        anim_u["ftcs"], anim_C 
    )
    anim_u["upwind"] = upwind_step(
        anim_u["upwind"], anim_C 
    )
    anim_u["lax"] = lax_step(
        anim_u["lax"], anim_C 
    )
    anim_u["btcs"] = btcs_step(
        anim_u["btcs"], anim_lu 
    )
    current_time = n * anim_dt 

    # Save selected frames
    if n % frame_stride == 0 or n == anim_steps:
        for scheme in anim_schemes:
            anim_states[scheme].append(
                anim_u[scheme].copy()
            )
        anim_exact.append(
            exact_solution(
                anim_x, current_time, square_pulse, anim_c
            )
        )
        anim_times.append(current_time)
    
# 5. Create The Five-Panel Figure =======================================================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

axes = axes.flatten()
scheme_titles = {
    "ftcs": "FTCS",
    "upwind": "Upwind",
    "lax": "Lax",
    "btcs": "BTCS"
}
numerical_lines = {}

for i, scheme in enumerate(anim_schemes):
    ax = axes[i]
    numerical_lines[scheme], = ax.plot(
        anim_x,
        anim_states[scheme][0],
        label="Numerical",
        linewidth=1.5
    )
    ax.plot(
        anim_x,
        anim_exact[0],
        "k--",
        label="Exact",
        linewidth=1.5
    )
    ax.set_title(scheme_titles[scheme])
    ax.set_xlabel("Position (x)")
    ax.set_ylabel("u(x, t)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend()

# fifth panel: exact solution by itself
axes[4].plot(
    anim_x,
    anim_exact[0],
    "k--",
    linewidth=1.8,
    label="Exact solution"
)

axes[4].set_title("Exact Solution")
axes[4].set_xlabel("Position (x)")
axes[4].set_ylabel("u(x, t)")
axes[4].set_xlim(0, 1)
axes[4].set_ylim(-0.5, 1.5)
axes[4].grid(True, alpha=0.3)
axes[4].legend()

# hide unused sixth panel
axes[5].axis("off")

# 6. Animation Update Function ====================================================================================
time_text = fig.text(
    0.5, 0.93, "",
    ha="center",
    fontsize=12
)
def update_animation(frame):
    for scheme in anim_schemes:
        numerical_lines[scheme].set_ydata(
            anim_states[scheme][frame]
        )
    axes[4].lines[0].set_ydata(
        anim_exact[frame]
    )
    time_text.set_text(
        f"Time = {anim_times[frame]:.4f}"
    )
    return (
        list(numerical_lines.values())
        + [axes[4].lines[0], time_text]
    )

# 7. Generate And Save The Animation ================================================================================
fig.suptitle(
    "Comparison of Numerical Advection Schemes",
    fontsize=15
)
plt.tight_layout(rect=[0, 0, 1, 0.90])
animation = FuncAnimation(
    fig, 
    update_animation,
    frames=len(anim_times),
    interval=50,
    blit=False
)
animation.save(
    "advection_schemes_animation.gif",
    writer=PillowWriter(fps=20)
)
print("Animation saved as advection_schemes_animation.gif")
plt.show()