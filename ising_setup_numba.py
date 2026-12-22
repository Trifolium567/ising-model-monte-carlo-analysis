import numba as nb  # ruff: ignore[undocumented-public-module]
import numpy as np
from numba.typed.typedlist import List as nblist

rng_type = nb.typeof(np.random.default_rng())
listofints_type = nb.extending.as_numba_type(list[int])  # ty: ignore[possibly-missing-submodule]


@nb.experimental.jitclass([
    ("rng", rng_type),
    ("system_array", nb.int64[:]),
    ("SHAPE", nb.int64[:]),
    ("SIZE", nb.int64),
    ("STRIDES", nb.int64[:]),
    ("NDIM", nb.int64),
    ("__index_array", nb.int64[:]), 
])
class IsingSystem:
    """An object which represents a system in the Ising Model.

    It stores the system as 1-d array, `system_array` and indexes through it using the
    `__getitem__` and `__setitem__` methods. These methods apply periodic boundary
    conditions.
    """

    def __init__(
            self,
            shape: tuple[int, ...],
            rng: np.random.Generator,
            ground_state: bool = False,
        ) -> None:

        self.rng = rng
        self.SHAPE = np.asarray(shape, dtype=np.int_)
        self.SIZE = np.prod(self.SHAPE)
        self.STRIDES = np.append(np.cumprod(self.SHAPE[-2::-1])[::-1], 1)
        if ground_state:
            self.system_array = np.full(self.SIZE, -1, dtype=np.int64)
        else:
            self.system_array = ((self.rng.integers(0, 2, self.SIZE) - 0.5) * 2
                                 ).astype(np.int64)
        self.NDIM = len(self.SHAPE)
        self.__index_array = np.arange(self.SIZE)  # name mangling to make this variable
        #                                          innaccessible outside this class
        #                                          definition (double underscore prefix)

    @property
    def shuffled_index_array(self) -> np.ndarray[tuple[int], np.dtype[np.int_]]:
        """A permuted sequence of indices of the flattened system array."""
        return self.rng.permutation(self.__index_array)

    def to_flatindex(
            self, ndindex: np.ndarray[tuple[int], np.dtype[np.int_]]
        ) -> np.int_:
        """Return the equivalent flat index from `ndindex`.

        Parameters
        ----------
        ndindex : ndarray[tuple[int], dtype[int_]]
            The n-d index in the form of a numpy array.

        Returns
        -------
        flatindex : numpy.int_
            the flat index of the numpy array.
        """
        ndindex = self.pbc(ndindex)
        return np.sum(ndindex * self.STRIDES)

    def to_ndindex(
            self, flatindex: np.int_ | int
        ) -> np.ndarray[tuple[int], np.dtype[np.int_]]:
        """Return the equivalent n-d index from `flatindex`.

        Parameters
        ----------
        flatindex : numpy.int_ | int
            The index into the flattened array of the system.

        Returns
        -------
        ndindex : ndarray[tuple[int], dtype[int_]]
            The n-dimentional index, in the form of a numpy array.
        """
        if self.NDIM == 1:
            return np.asarray([flatindex])
        
        ndindex = np.zeros(self.NDIM)
        floordiv, remainder = divmod(flatindex, self.STRIDES[0])
        ndindex[0] = floordiv  # first one separately
        for i in range(1, self.NDIM - 1):
            floordiv, remainder = divmod(remainder, self.STRIDES[i])
            ndindex[i] = floordiv
        ndindex[-1] = remainder  # last one separately since looping over the last one
        #                          is unnecessary
        return ndindex.astype(np.int_)

    def pbc(self, ndindex):  # periodic boundary conditions
        """Apply periodic boundary conditions to an `ndindex`."""
        return np.remainder(ndindex, self.SHAPE)

    def __getitem__(
            self,
            ndindex: np.ndarray[tuple[int], np.dtype[np.int_]]
        ) -> int | np.int_:
        """Return IsingSystem[index] where index is a n-d index."""
        ndindex = np.asarray(ndindex)
        return self.system_array[self.to_flatindex(self.pbc(ndindex))]

    def __setitem__(
            self, ndindex: np.typing.ArrayLike,
            value: np.int_ | int
        ):
        """Set the value at IsingSystem[index] where index is an n-d index."""
        ndindex = np.asarray(ndindex)
        self.system_array[self.to_flatindex(self.pbc(ndindex))] = value

    def calculate_energy(self) -> np.int_:
        """Return the Energy of the system."""
        energy = np.int_(0)
        _ = np.zeros(self.NDIM, dtype=np.int8)
        for i in range(self.NDIM):
            _[i] = 1
            for j in range(self.SIZE):
                index = self.to_ndindex(j)
                energy += self[index] * self[index + _]
            _[i] = 0

        return energy * -1  # since -1J in hamiltonian

    def calculate_magnetisation(self) -> np.int_:
        """Return the magnetisation of the system."""
        return np.sum(self.system_array)

    def check_energy(self, ndindex) -> np.int_:
        """Return the energy in the bonds that the spin at `ndindex` participates in."""
        ndindex = np.asarray(ndindex)
        Delta_E = 0

        # find nearest neighbours (in this case, this is the ones up, down, left and
        # right to the spin at ndindex)
        _ = np.zeros(self.NDIM, dtype=np.int8)
        for i in range(self.NDIM):
            _[i] = 1
            Delta_E += self[ndindex + _]
            Delta_E += self[ndindex - _]
            _[i] = 0
        Delta_E *= self[ndindex] * (-1)

        # *-1 because it is -J in the hamiltonian
        
        # defined outside the jitclass to make use of numba parallelisation,
        # which is not supported for a jitclass yet.
        return Delta_E  # ty: ignore[invalid-explicit-return]

    def spatial_correlation(self) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.float64]]
    ]:
        """Return the spatial correlation, G(r) of the system.

        The correlation between two points in the system is (s_i * s_j)

        Returns
        -------
        r, G(r) : tuple[ndarray[tuple[int], dtype[float64]],
                        ndarray[tuple[int], dtype[float64]]]
            Where r and G(r) are 1-d numpy arrays of the same length.
        """
        # defined outside the jitclass to make use of numba parallelisation,
        # which is not supported for a jitclass yet.
        return _parallelised_correlation_function(self)

    def metropolis(
            self, temperature: float,
            n: np.int_ | int = 1
        ) -> tuple[
            np.ndarray[tuple[int, int], np.dtype[np.int_]],
            np.ndarray[tuple[int], np.dtype[np.int_]],
        ]:
        """Compute the metropolis algorithm `n` times and return Delta S and Delta E.

        The metropolis algorithm:
            1.  Makes an alteration to one randomly chosen
                particle
            2.  Calculates the change in energy that
                the alteration would have caused.
            3. Then if the energy:
                a)  decreases, always
                    accept the change
                b)  does not change, always
                    reject the change
                c)  increases, accept the
                    change with a probability
                    exp(- change_in_energy / (k_B * T ))
    
        This function will:
            -   never make an alteration that keeps the energy the same
            -   flip one 'spin' in the IsingSystem in place `n` times
            -   return the change in energy due to those flips

        Parameters
        ----------
        temperature : float
            The temperature at which the system is in for the algorithm
        n : numpy.int_ | int, optional
            The number of iterations of the algorithm to compute, by default 1

        Returns
        -------
        [[Delta_E, Delta_S], ...] : ndarray[tuple[int, int], dtype[int_]]
            The change in spin (Delta_S) and change in energy (Delta_E) in
            the form of the an numpy array of shape (n, 2) with each element being
            the [Delta_E, Delta_S] of each iteration.
        [index, ...] : ndarray[tuple[int, int], dtype[int_]]
            The indices of the spins that were flipped in each iteration
        """
        results_array = np.zeros((n, 2), dtype=np.int_)
        flipped_spin = np.zeros(n, dtype=np.int_)
        for i in range(n):
            while True:
                flatindex = self.rng.integers(0, self.SIZE)
                ndindex = self.to_ndindex(flatindex)  # ty: ignore[invalid-argument-type]

                bonds_E = self.check_energy(ndindex)

                # Delta_E = -2 * bonds_E
                # prob_accept = np.exp(-Delta_E / temperature)
                prob_accept = np.exp(2 * bonds_E / temperature)
                if bonds_E > 0 or (
                    bonds_E < 0 and self.rng.random() <= prob_accept
                ):
                    bonds_E *= -2
                    self[ndindex] *= -1
                    # change_in_spin = system[index] * 2
                    break
                # if Delta_E = 0 then loop again

            results_array[i, 0] = bonds_E
            results_array[i, 1] = self[ndindex] * 2
            flipped_spin[i] = flatindex

        return results_array, flipped_spin
    
    def metropolis_finite(
            self, temperature: np.float64 | float,
            n: np.int_ | int = 1,
            level_of_patience: np.int_ | int = 3,
        ) -> tuple[
            np.ndarray[tuple[int, int], np.dtype[np.int_]],
            np.ndarray[tuple[int], np.dtype[np.int_]]
        ]:
        """Perform `n` iterations of a modified Metropolis algorithm.

        This algorithm is designed to increase the acceptance rate
        and convergence of the Metropolis algorithm by forcing
        acceptance past a point. Instead of choosing a random index
        via the normal distribution, it shuffles an array containing
        the indexes of all the values in the system and iterates through
        the array `level_of_patience` times before then forcing an alteration,
        accepting the first possible alteration that either doesn't
        change the energy or increases the energy.

        This function will:
            -   flip a 'spin' in the IsingSystem in place `n` times
            -   return  the change in energy and spin due to those flips

        Parameters
        ----------
        temperature : float
            The temperature at which the system is at when computing the algorithm.
        level_of_patience : numpy.int_ | int, optional
            The number of times to iterate throught the whole system before forcing a
            change. A higher value will get you a more accurate answer. By default 2
        n : numpy.int_ | int, optional
            The number of times to perform the metropolis algorithm, by default 1

        Returns
        -------
        [[Delta_E, Delta_S], ...] : ndarray[tuple[int, int], dtype[int_]]
            The change in spin (Delta_S) and change in energy (Delta_E) in
            the form of the an numpy array of shape (n, 2) with each element being
            the [Delta_E, Delta_S] of each iteration.
        [index, ...] : ndarray[tuple[int, int], dtype[int_]]
            The indices of the spins that were flipped in each iteration

        See Also
        --------
        IsingSystem.metropolis
            This is the original algorithm that this one is based on. It loops
            infinite times until something happens but metropolis_finite doesn't.
            (Which is why it is named as such.)
        """
        # for looping through the whole grid randomly allows knowing
        # that the whole system has been checked
        results_array = np.zeros((n, 2), dtype=np.int_)
        flipped_spin = np.zeros(n, dtype=np.int_)
        
        for i in range(n):
            upindex_is_not_saved = True
            flipped = False
            for _ in range(level_of_patience):
                for index in self.shuffled_index_array:
                    ndindex = self.to_ndindex(index)

                    bonds_E = self.check_energy(ndindex)

                    # Delta_E = -2 * bonds_E
                    # prob_accept = np.exp(-Delta_E / temperature)
                    prob_accept = np.exp(2 * bonds_E / temperature)
                    if bonds_E > 0 \
                        or (bonds_E < 0 and self.rng.random() <= prob_accept):
                        bonds_E *= -2
                        self[ndindex] *= -1
                        # change_in_spin = system[*index] * 2
                        flipped = True
                        break
                    elif upindex_is_not_saved:  # and Delta_E <= 0
                        # save index of first one that would go up
                        # or stay the same
                        upindex = ndindex.copy()
                        upindex_is_not_saved = False
                if flipped:
                    results_array[i, 0] = bonds_E
                    results_array[i, 1] = self[ndindex] * 2
                    flipped_spin[i] = index
                    break
            else:  # the below code does not execute if the for loop above is broken out
                #                                        of (i.e. something was flipped)
                # if nothing happened, system is stuck in local minimum.
                # The only thing that can be done is flip a state up
                # such that it increases in energy or does not change it
                # to try and get a configuration which can decrease
                # further in energy

                # flip the first one that would increase energy
                # (or keep it the same)
                bonds_E = self.check_energy(upindex)
                bonds_E *= -2
                self[upindex] *= -1
                # change_in_spin = system[index] * 2
                results_array[i, 0] = bonds_E
                results_array[i, 1] = self[upindex] * 2
                flipped_spin[i] = self.to_flatindex(upindex)

        return results_array, flipped_spin

    def metropolis_proportional(
            self,
            temperature: np.float64 | float,
            n: np.int_ | int = 1
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int], np.dtype[np.int_]]
    ]:
        """
        Perform `n` iterations of the algorithm described in this function.

        This algorithm is based off of the metropolis algorithm. It keeps track of the
        energies of the bonds the spin participates in and chooses a spin to flip based
        on those energies. It groups particles based on the change in energy if they
        were to be flipped. It then calculates the probability that the metropolis
        algorithm would choose to flip a spin within each group. It randomly chooses a
        group based on those probabilities and then, once again, randomly chooses a
        particle within the group. This algorithm removes the need for iterating until
        something happens. Every iteration results in a flipped spin.

        This function will:
            -   never make an alteration that keeps the energy the same
            -   flip a 'spin' in the IsingSystem in place `n` times
            -   return the change in energy due to those flips

        Parameters
        ----------
        temperature : numpy.float64 | float
            The temperature at which the system is in when the algorithm is run.
        n : np.int_ | int, optional
            The number of times to run the algorithm, by default 1

        Returns
        -------
        [[Delta_E, Delta_S], ...] : ndarray[tuple[int, int], dtype[int_]]
            The change in spin (Delta_S) and change in energy (Delta_E) in
            the form of the an numpy array of shape (n, 2) with each element being
            the [Delta_E, Delta_S] of each iteration.
        [index, ...] : ndarray[tuple[int, int], dtype[int_]]
            The indices of the spins that were flipped in each iteration
        """
        results_array = np.zeros((n, 2), dtype=np.int_)
        flipped_spin = np.zeros(n, dtype=np.int_)

        Delta_E_array = np.zeros(self.SIZE, dtype=np.int_)
        for j in range(self.SIZE):
            Delta_E_array[j] = self.check_energy(self.to_ndindex(j))

        Delta_E_array = -2 * Delta_E_array

        # group the spins by their Delta E's. (ignore Delta E == 0)
        Delta_E_less_zero_group = self.__index_array[Delta_E_array < 0]
        n_Delta_E_less_zero = len(Delta_E_less_zero_group)
        Delta_E_less_zero_group = nblist(Delta_E_less_zero_group)

        n_groups = self.NDIM
        Delta_E_greater_zero_groups = nblist.empty_list(listofints_type, n_groups)
        n_Delta_E_greater_zero = np.zeros(n_groups, dtype=np.int_)
        Delta_E_greater_zero_values = np.arange(4, 4 * self.NDIM + 1, 4)
        # The above array is the possible sum of the bond values of one spin; it is not
        # at its final value yet

        # get Delta E > 0 groups
        for j in range(n_groups):
            Delta_E_group = self.__index_array[Delta_E_array
                                               == Delta_E_greater_zero_values[j]]
            n_Delta_E_greater_zero[j] = len(Delta_E_group)
            Delta_E_group = nblist(Delta_E_group)
            Delta_E_greater_zero_groups.append(Delta_E_group)

        for i in range(n):
            # calculate probability of choosing each group
            Y = n_Delta_E_greater_zero * np.exp(- Delta_E_greater_zero_values 
                                                / temperature)
            denominator = np.sum(Y) + n_Delta_E_less_zero

            group_probabilities = Y / denominator

            key = np.argsort(group_probabilities)
            # pick value
            group_probabilities.sort()
            # sorting the array and figuring out the desired value from
            # the key makes the function more robust to floating point errors.
            group_bounds = np.cumsum(group_probabilities)
            check_value = self.rng.random()
            picked_group = np.count_nonzero(check_value > group_bounds)

            # if the picked group is one corresponding to a probability that is equal to
            # zero, then the desired group is the one before it.
            zero_prob_groups = np.nonzero(group_probabilities == 0)[0]
            while picked_group in zero_prob_groups:
                picked_group -= 1

            if picked_group == n_groups:
                # this means Delta E < 0 chosen
                # flip one from Delta E < 0
                group_index: np.int_ = self.rng.integers(0, n_Delta_E_less_zero)
                flat_sysindex: int = Delta_E_less_zero_group[group_index]  # ty: ignore[invalid-argument-type]
                self.system_array[flat_sysindex] *= -1  # flip
                Delta_E = Delta_E_array[flat_sysindex]  # Delta_E for previous spin

                results_array[i, 0] = Delta_E
                results_array[i, 1] = 2 * self.system_array[flat_sysindex]
                flipped_spin[i] = flat_sysindex

                # recalculate and reassign groups for: less than zero, greater than zero
                # do not need to consider for Delta E == 0 since if a spin is flipped at
                # this stage, the new Delta E if it were to be picked again will never 
                # be 0

                # reassign groups for the flipped spin
                del Delta_E_less_zero_group[group_index]
                new_group = int(- Delta_E / 4) - 1
                # the negative of Delta_E is taken because what is needed here is the
                # Delta_E for the flipped spin if it were to be flipped again.
                Delta_E_greater_zero_groups[new_group].append(flat_sysindex)

                # update the values used to calcualte the probability for flipped spin
                Delta_E_array[flat_sysindex] *= -1
                n_Delta_E_less_zero -= 1
                n_Delta_E_greater_zero[new_group] += 1
            else:  # a Delta E > 0 group was picked
                # get the actual picked group
                picked_group = key[picked_group]
                # flip the corresponding spin
                group_index = self.rng.integers(0, n_Delta_E_greater_zero[picked_group])
                flat_sysindex = Delta_E_greater_zero_groups[picked_group][group_index]
                self.system_array[flat_sysindex] *= -1
                Delta_E = Delta_E_array[flat_sysindex]

                results_array[i, 0] = Delta_E
                results_array[i, 1] = 2 * self.system_array[flat_sysindex]
                flipped_spin[i] = flat_sysindex

                # recalculate and reassign groups for: less than zero, greater than zero
                # do not need to consider for Delta E == 0 since if a spin is flipped at
                # this stage, the new Delta E if it were to be picked again will never 
                # be 0

                # reassign groups for the flipped spin
                del Delta_E_greater_zero_groups[picked_group][group_index]
                # Delta_E > 0 flipped will always be Delta_E < 0
                Delta_E_less_zero_group.append(flat_sysindex)

                # update the values used to calculate the probability for flipped spin
                Delta_E_array[flat_sysindex] *= -1

                n_Delta_E_greater_zero[picked_group] -= 1
                n_Delta_E_less_zero += 1

            # reassign groups / update values for the adjacent spins
            _ = np.zeros(self.NDIM, dtype=np.int_)
            nd_sysindex = self.to_ndindex(flat_sysindex)
            for j in range(self.NDIM):
                _[j] = 1
                adjacent_index: np.int_ = self.to_flatindex(nd_sysindex + _)

                # find current group of adjacent cell and remove it
                Delta_E = Delta_E_array[adjacent_index]
                if Delta_E < 0:
                    Delta_E_less_zero_group.remove(adjacent_index)
                    n_Delta_E_less_zero -= 1
                elif Delta_E > 0:
                    current_group = int(Delta_E / 4) - 1
                    Delta_E_greater_zero_groups[current_group].remove(adjacent_index)
                    n_Delta_E_greater_zero[current_group] -= 1

                # add to the new group and update values
                Delta_E_array[adjacent_index] += 4 * self.system_array[flat_sysindex] \
                    * self.system_array[adjacent_index]
                Delta_E = Delta_E_array[adjacent_index]
                if Delta_E < 0:
                    Delta_E_less_zero_group.append(adjacent_index)
                    n_Delta_E_less_zero += 1
                elif Delta_E > 0:
                    new_group = int(Delta_E / 4) - 1
                    Delta_E_greater_zero_groups[new_group].append(adjacent_index)
                    n_Delta_E_greater_zero[new_group] += 1

                adjacent_index: np.int_ = self.to_flatindex(nd_sysindex - _)

                # find current group of the opposite adjacent cell and remove it
                Delta_E = Delta_E_array[adjacent_index]
                if Delta_E < 0:
                    Delta_E_less_zero_group.remove(adjacent_index)
                    n_Delta_E_less_zero -= 1
                elif Delta_E > 0:
                    current_group = int(Delta_E / 4) - 1
                    Delta_E_greater_zero_groups[current_group].remove(adjacent_index)
                    n_Delta_E_greater_zero[current_group] -= 1

                # add to the new group and update values
                Delta_E_array[adjacent_index] += 4 * self.system_array[flat_sysindex] \
                    * self.system_array[adjacent_index]
                Delta_E = Delta_E_array[adjacent_index]
                if Delta_E < 0:
                    Delta_E_less_zero_group.append(adjacent_index)
                    n_Delta_E_less_zero += 1
                elif Delta_E > 0:
                    new_group = int(Delta_E / 4) - 1
                    Delta_E_greater_zero_groups[new_group].append(adjacent_index)
                    n_Delta_E_greater_zero[new_group] += 1

                _[j] = 0

        return results_array, flipped_spin


@nb.jit(parallel=True)
def _parallelised_correlation_function(
        isingsystem: IsingSystem
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.float64]]
    ]:
    index0, index1 = np.triu_indices(isingsystem.SIZE, 1)  # find unique combinations  # ty: ignore[invalid-argument-type]
    n_combinations = len(index0)
    G_raw = np.zeros(n_combinations)  # initialise empty arrays
    r_raw = np.zeros(n_combinations)
    for i in nb.prange(n_combinations):  # run through all the combinations
        j = index0[i]
        k = index1[i]
        # find the vector from one point to another
        vector = isingsystem.to_ndindex(j) - isingsystem.to_ndindex(k)
        r = 0
        # take length^2 of shortest equivalent vector (periodic boundary conditions)
        for l in range(isingsystem.NDIM):  # ruff: ignore[ambiguous-variable-name]
            _ = abs(vector[l])
            r += min(_, isingsystem.SHAPE[l] - _)**2
        r_raw[i] = r
        # calculate correlation
        G = isingsystem.system_array[j] * isingsystem.system_array[k]
        G_raw[i] = G

    r_raw = np.sqrt(r_raw)  # sqrt the length^2 to get length

    # take mean of all the r and G in such a way to get estimate of <s_i, s_j>
    r_values = np.unique(r_raw)
    r_values.sort()

    G_values = np.zeros_like(r_values)

    for i in nb.prange(len(r_values)):
        G_values[i] = np.mean(G_raw[r_raw == r_values[i]])

    return r_values, G_values
