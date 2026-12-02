import numpy as np
from numba.core.registry import CPUDispatcher
from collections.abc import Callable

from mga.commons.types import npfloat, npint
from mga.utils import typing


class OptimizationProblem:
    """
    Encapsulates the definition of the optimization problem.
    This includes the objective function, variable bounds, and optimization sense.
    """
    def __init__(  # noqa: C901
        self,
        objective: Callable,
        bounds: tuple[np.ndarray, np.ndarray],
        maximize: bool = False,
        vectorized: bool = False,
        constraints: bool = False,
        return_scaled: bool = False,
        scaled_ndim: int | None = None,
        integrality: bool | np.ndarray[bool] = False,
        fargs: tuple = (),
        fkwargs: dict = None,
    ):
        """
        Initializes the optimization problem definition.
        """
        fkwargs = {} if fkwargs is None else fkwargs
        # Sanitize inputs
        typing.sanitize_type(objective, Callable, "objective")
        typing.sanitize_type(bounds, "arraylike", "bounds")
        typing.sanitize_array_type(bounds, "arraylike", "bounds")
        if len(bounds) != 2:
            raise ValueError(f"'bounds' expected length 2 i.e. (lower, upper). Received length: {len(bounds)}")
        for i, bound in enumerate(bounds):
            name = f"bounds[{i}]"
            typing.sanitize_array_type(bound, "numeric", name)
            typing.sanitize_array_type(bound, "finite", name)
            if len(bound) == 0:
                raise ValueError(f"'{name}' must have length > 0")

        if len(bounds[0]) != len(bounds[1]):
            raise ValueError("Upper and lower bound shapes must match."
                             f"Lower: {len(bounds[0])}, Upper: {len(bounds[1])}")

        # Other parameters
        typing.sanitize_type(maximize, "boolean", "maximize")
        typing.sanitize_type(vectorized, "boolean", "vectorized")
        typing.sanitize_type(constraints, "boolean", "constraints")
        typing.sanitize_type(return_scaled, "boolean", "return_scaled")
        if scaled_ndim is not None:
            typing.sanitize_type(scaled_ndim, "integer", "scaled_ndim")

        if typing.is_boolean(integrality):
            integrality = integrality * np.ones(len(bounds[0]), np.bool_)
        elif integrality is None:
            integrality = np.zeros(len(bounds[0]), np.bool_)

        typing.sanitize_type(fargs, tuple, "fargs")
        typing.sanitize_type(fkwargs, dict, "fkwargs")

        # instantiation
        self.objective = objective
        if isinstance(objective, CPUDispatcher):
            self.objective_jitted = True
        else:
            self.objective_jitted = False

        self.lower_bounds, self.upper_bounds = bounds
        self.lower_bounds = self.lower_bounds.astype(npfloat)
        self.upper_bounds = self.upper_bounds.astype(npfloat)
        assert (self.lower_bounds <= self.upper_bounds).all()
        self.ndim = len(self.lower_bounds)

        self.maximize = maximize
        self.vectorized = vectorized
        self.constraints = constraints
        self.return_scaled = return_scaled
        self.scaled_ndim = npint(scaled_ndim) if scaled_ndim is not None else self.ndim
        self.fargs = fargs
        self.fkwargs = fkwargs

        self.integrality = integrality
        self.booleanality = (((self.upper_bounds - self.lower_bounds) == 1) & self.integrality)
