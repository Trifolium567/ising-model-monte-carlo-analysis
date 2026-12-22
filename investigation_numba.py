# %%  # ruff: ignore[undocumented-public-module]
import numpy as np  # ruff: ignore[undocumented-public-module]
import numba as nb
import scipy as sp
import time
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

from ising_setup_numba import IsingSystem

rng = np.random.default_rng(1925345)

# %%

# See what happens
temperature = 1
edge_length = 1000

# compute `iteration_number` times at T = 1J for 1D system

# use metropolis function
a = IsingSystem((edge_length,), rng)
iteration_number = np.int_(a.SIZE * 100)

initial_E = a.calculate_energy()
initial_M = a.calculate_magnetisation()

fig_e, ax_e = plt.subplots()
fig_m, ax_m = plt.subplots()

data, _ = a.metropolis(temperature, iteration_number)
e, m = data.T

e = (e.cumsum() + initial_E) / a.SIZE
m = abs((m.cumsum() + initial_M) / a.SIZE)
t = np.arange(1, iteration_number + 1)

ax_e.plot(t, e, label="metropolis")
ax_m.plot(t, m, label="metropolis")

# use metropolis_checkall function
b = IsingSystem((edge_length,), rng)

initial_E = b.calculate_energy()
initial_M = b.calculate_magnetisation()

data, _ = b.metropolis_finite(temperature, iteration_number)
e, m = data.T

e = (e.cumsum() + initial_E) / b.SIZE
m = abs((m.cumsum() + initial_M) / b.SIZE)
t = np.arange(1, iteration_number + 1)

ax_e.plot(t, e, label="metropolis_checkall")
ax_m.plot(t, m, label="metropolis_checkall")

ax_e.set_title(f"Energy of 1-d system over time at T = {temperature}J "
               "for metropolis function")
ax_e.set_xlabel("Iterations")
ax_e.set_ylabel(r"e ($\frac{E}{N}$) / J")
ax_e.legend()

ax_m.set_title(f"<s> of 1-d system over time at T = {temperature}J"
               " for metropolis function")
ax_m.set_xlabel("Iterations")
ax_m.set_ylabel(r"m ($\frac{M}{N}$)")
ax_m.legend()
plt.show()

a.metropolis_proportional(1, 2)  # to make sure it is compiled

# %%
# -------------- now 2d system
edge_length = 50

# how many iterations / size since moving average changed?
# run more than once to account for randomness
broken_out = False
test_temperatures = np.linspace(0.8, 1, 5)
for i in range(3):
    rng = np.random.default_rng(1925345 - i)
    for temperature in test_temperatures:
        a = IsingSystem((edge_length, edge_length), rng)
        b = IsingSystem((edge_length, edge_length), rng)
        c = IsingSystem((edge_length, edge_length), rng)

        iteration_number = np.int_(a.SIZE * 20)

        fig_e, ax_e = plt.subplots()
        fig_m, ax_m = plt.subplots()

        initial_E = a.calculate_energy()
        initial_M = a.calculate_magnetisation()

        if i == 0 and temperature == 0.8:
            initial_system_metr = a.system_array.copy()

        before = time.time()
        data, _ = a.metropolis(temperature, iteration_number)
        after = time.time()
        e, m = data.T

        e = (e.cumsum() + initial_E) / a.SIZE
        m = abs((m.cumsum() + initial_M) / a.SIZE)
        t = np.arange(1, iteration_number + 1) / a.SIZE

        if i == 0 and temperature == 0.8:
            e_gif_metr = e.copy()
            m_gif_metr = m.copy()
            t_gif_metr = t.copy()
            flipped_spins_metr = _.copy()
            broken_out = True

        ax_e.plot(t, e, label=f"metropolis, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        # use metropolis_finite function

        initial_E = b.calculate_energy()
        initial_M = b.calculate_magnetisation()

        before = time.time()
        data, _ = b.metropolis_finite(temperature, iteration_number)
        after = time.time()
        e, m = data.T

        e = (e.cumsum() + initial_E) / b.SIZE
        m = abs((m.cumsum() + initial_M) / b.SIZE)
        t = np.arange(1, iteration_number + 1) / b.SIZE
        
        ax_e.plot(t, e, label=f"metropolis_finite, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis_finite, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        # use metropolis_proportional function

        initial_E = c.calculate_energy()
        initial_M = c.calculate_magnetisation()

        if i == 0 and temperature == 0.8:
            initial_system_metr_prop = c.system_array.copy()

        before = time.time()
        data, _ = c.metropolis_proportional(temperature, iteration_number)
        after = time.time()
        e, m = data.T

        e = (e.cumsum() + initial_E) / c.SIZE
        m = abs((m.cumsum() + initial_M) / c.SIZE)
        t = np.arange(1, iteration_number + 1) / c.SIZE
        
        if i == 0 and temperature == 0.8:
            e_gif_metr_prop = e.copy()
            m_gif_metr_prop = m.copy()
            t_gif_metr_prop = t.copy()
            flipped_spins_metr_prop = _.copy()
            broken_out = True
            # break

        ax_e.plot(t, e, label=f"metropolis_proportional, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis_proportional, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        ax_e.set_title(f"Energy/size of 2-d system over iterations at T={temperature}J")
        ax_e.set_xlabel("Iterations / size")
        ax_e.set_ylabel(r"e ($\frac{E}{N}$) / J")
        ax_e.legend()

        ax_m.set_title(f"M/size of 2-d system over iterations at T={temperature}J")
        ax_m.set_xlabel("Iterations / size")
        ax_m.set_ylabel(r"m ($\frac{M}{N}$)")
        ax_m.legend()
        # fig_e.savefig(f"data/alg_compare/2d_{edge_length}_T"
        #               f"{temperature:.2f}_e_{i + 1}_test2.svg",
        #               format="svg")
        # fig_m.savefig(f"data/alg_compare/2d_{edge_length}_T"
        #               f"{temperature:.2f}_m_{i + 1}_test2.svg",
        #               format="svg")
        print(temperature)
        fig_e.clear()
        fig_m.clear()
        plt.close(fig_e)
        plt.close(fig_m)
    if broken_out:
        break


# %%
system_shape = tuple(c.SHAPE)
fig_e.clear()
fig_m.clear()
plt.close(fig_e)
plt.close(fig_m)

fig, axes = plt.subplot_mosaic([["e"], ["m"], ["system"]],
                               height_ratios=[2, 2, 5],
                               width_ratios=[1])


e_line = axes["e"].plot([], [])[0]
m_line = axes["m"].plot([], [])[0]

axes["e"].set_xlim(0, iteration_number + 1)  # ty: ignore[invalid-argument-type]
axes["m"].set_xlim(0, iteration_number + 1)  # ty: ignore[invalid-argument-type]
axes["e"].set_ylabel("e")
axes["m"].set_ylabel("m")
skip_iterations = 50
fps = np.floor(iteration_number / 20 / skip_iterations)
systems_array = np.zeros((iteration_number + 1, c.SIZE))

systems_array[0] = initial_system_metr

for i in range(1, iteration_number + 1):
    initial_system_metr[flipped_spins_metr[i - 1]] *= -1
    systems_array[i] = initial_system_metr


def animate(i):  # ruff: ignore[undocumented-public-function]
    print(i, end="\r")
    i *= skip_iterations
    axes["system"].clear()
    axes["e"].clear()
    axes["m"].clear()
    axes["e"].set_ylabel("e")
    axes["m"].set_ylabel("m")
    e_line = axes["e"].plot(t_gif_metr[0:i + 1], e_gif_metr[0:i + 1])[0]
    m_line = axes["m"].plot(t_gif_metr[0:i + 1], m_gif_metr[0:i + 1])[0]
    image = axes["system"].imshow(systems_array[i].reshape(system_shape))
    return [e_line, m_line, image]


anim = FuncAnimation(fig, animate,
                     frames=range(int(np.floor(iteration_number / skip_iterations))),
                     interval=1 / fps)

anim.save("metr.mp4", fps=fps)
plt.show()
print("Done")

# %%
# investigate correlation length


@nb.jit
def correlation_calculations(isingsystem, points, step, upper_T, lower_T, n_T):  # ruff: ignore[undocumented-public-function]
    T = np.linspace(upper_T, lower_T, n_T)
    _r, _ = isingsystem.spatial_correlation()
    n_r = len(_r)
    _e_over_T = np.zeros(n_T)
    _c_V_over_T = np.zeros(n_T)
    _m_over_T = np.zeros(n_T)
    _correlation_over_T = np.zeros((n_T, n_r))
    for j in range(n_T):
        # allow to go to equilibrium
        isingsystem.metropolis_proportional(T[j], isingsystem.SIZE * 20)
        E_ = np.zeros(points)
        m_ = np.zeros(points)
        G_ = np.zeros((points, n_r))

        for i in range(points):
            initial_E = isingsystem.calculate_energy()
            initial_M = isingsystem.calculate_magnetisation()

            # compute `step` times between recordings so that one recording
            # is not correlated to the next
            data, _ = isingsystem.metropolis_proportional(T[j], step)
            _r, G = isingsystem.spatial_correlation()

            # calculate values
            E, M = data.T
            E = np.sum(E) + initial_E
            M = np.sum(M) + initial_M
            m_[i] = np.abs(M)
            E_[i] = E
            G_[i] = G
        
        E_bar = np.mean(E_)
        E_var = np.sum((E_ - E_bar)**2) / (points - 1)
        c_V = E_var / T[j]**2
        _e_over_T[j] = E_bar
        _c_V_over_T[j] = c_V
        _m_over_T[j] = np.mean(m_)
        _correlation_over_T[j] = np.sum(G_, axis=0) / points

        print(T[j])
    _e_over_T /= isingsystem.SIZE
    _m_over_T /= isingsystem.SIZE
    _c_V_over_T /= isingsystem.SIZE

    return T, _e_over_T, _m_over_T, _c_V_over_T, _r, _correlation_over_T


# %%
edge_length = 50
d = IsingSystem((edge_length, edge_length), rng)

points = 200
step = b.SIZE * 6
n_T = 100

temperatures, e_over_T, m_over_T, c_V_over_T, r, correlation_over_T = \
    correlation_calculations(
    d, points, step, 4, 0.02, n_T
)

# %%

plt.scatter(temperatures, e_over_T)
plt.title("Internal Energy per Spin over Temperature,"
          f" \n ${edge_length} \\times {edge_length}$ system")
plt.xlabel(r"Temperature / J $\mathrm{k_B ^  {-1}}$")
plt.ylabel("Internal Energy per Spin / J")
plt.show()
plt.scatter(temperatures, m_over_T)
plt.title("|M| over Temperature"
          f" \n ${edge_length} \\times {edge_length}$ system")
plt.xlabel(r"Temperature / J $\mathrm{k_B ^  {-1}}$")
plt.ylabel("|Sum over the system| / size")
plt.show()
plt.scatter(temperatures, c_V_over_T)
plt.title("Heat Capacity over Temperature"
          f" \n ${edge_length} \\times {edge_length}$ system")
plt.xlabel(r"Temperature / J $\mathrm{k_B ^  {-1}}$")
plt.ylabel("Heat Capacity per spin / $k_B$")
plt.show()

# find correlation length:

def expected_correlation(r, l):  # ruff: ignore[ambiguous-variable-name, missing-blank-lines-before-top-level-definition, undocumented-public-function]
    return np.exp(-r / l)


lengths = []
for i in range(n_T):
    popt, pcov = sp.optimize.curve_fit(
        expected_correlation, r, correlation_over_T[i]
    )
    lengths.append(popt[0])
    print(temperatures[i], popt[0])

lengths = np.array(lengths)

# fit correlation lengths to a power law

def power_law(x, a, b):  # ruff: ignore[missing-blank-lines-before-top-level-definition, undocumented-public-function]
    return np.abs(x - a) ** b

popt, pcov = sp.optimize.curve_fit(  # ruff: ignore[missing-blank-lines-after-top-level-definition]
    power_law, temperatures, lengths, p0=[2.25, -0.4]
)
x = temperatures

print(popt)
plt.plot(x, power_law(x, popt[0], popt[1]),
         label=f"fit, $T_c = {popt[0]}$ \n$\\alpha$ = {popt[1]}",
         color="red")
plt.scatter(temperatures, lengths, marker=".", label="data")
plt.title("Correlation Length over temperature fit to |T - T$_c$|$^\\alpha$"
          f" \n ${edge_length} \\times {edge_length}$ system")
plt.xlabel("Temperature, T / J $\\mathrm{k_B ^{-1}}$")
plt.ylabel("Correlation")
plt.legend()
plt.show()

plt.loglog(temperatures, lengths, marker=".", linestyle="", label="data")
plt.loglog(
    x,
    power_law(x, popt[0], popt[1]),
    label=f"fit, T$_c$ = {popt[0]}, \n$\\alpha$ = {popt[1]}",
    color="red",
)
plt.title("Correlation Length over temperature fit to |T - T$_c$|$^\\alpha$"
          f" \n ${edge_length} \\times {edge_length}$ system")
plt.xlabel("Temperature, T / J $\\mathrm{k_B ^{-1}}$")
plt.ylabel("Correlation")
plt.legend()
plt.show()

plt.pcolormesh(r, temperatures, correlation_over_T)
plt.colorbar()
plt.title("Correlation as a function of r and T")
plt.ylabel("Temperature, T / J $\\mathrm{k_B ^  {-1}}$")
plt.xlabel("Distance, r")
plt.show()

# %%
