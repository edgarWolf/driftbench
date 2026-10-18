from abc import ABCMeta, abstractmethod
import jax
import jax.numpy as jnp
from jax import (
    grad,
    vmap,
    jit,
)
from jax.scipy.optimize import minimize
from functools import partial
from bisect import bisect_left, insort
import numpy as np

jax.config.update("jax_enable_x64", True)

# Bound the work paid by every lane before recovering only the failed curves.
_BATCH_FIT_ATTEMPTS = 3


class Solver(metaclass=ABCMeta):
    """
    Represents a backend for solving an optimization problem.
    """

    @abstractmethod
    def solve(self, X):
        """
        Solves an optimization problem defined by the solver.

        Args:
            X (list-like): Input to optimize according to solver instance.

        Returns:
            (np.ndarray|jnp.ndarray): The parameters obtained by solving the optimzation problem.
        """
        pass


class JaxCurveGenerationSolver(Solver):
    """
    Fits latent information according to a given function.
    """

    def __init__(self, f, w0, max_fit_attemps, vectorize=True):
        """
        Args:
            f (Callable): The function.
            w0 (list-like): The initial guess for the solution.
            max_fit_attemps (int): Maximum additional minimizations after a failed initial fit.
            vectorize (bool): Whether to vectorize the optimization over multiple latent information instances.
        """
        self.f = jit(vmap(partial(f), in_axes=(None, 0)))
        df_dx = grad(f, argnums=1)
        df_dx2 = grad(df_dx, argnums=1)
        self.df_dx = jit(vmap(partial(df_dx), in_axes=(None, 0)))
        self.df_dx2 = jit(vmap(partial(df_dx2), in_axes=(None, 0)))
        self.w0 = jnp.array(w0)
        self.max_fit_attempts = max_fit_attemps
        self.vectorize = vectorize
        if max_fit_attemps < 0:
            raise ValueError("max_fit_attemps must be nonnegative")
        self.success_mask = None
        self.attempts = None
        fit = _make_fit(
            self.f, self.df_dx, self.df_dx2, self.w0,
            min(self.max_fit_attempts, _BATCH_FIT_ATTEMPTS - 1) if vectorize else self.max_fit_attempts,
            restart_from_initial=not vectorize,
        )
        self.min_func = jit(vmap(fit)) if vectorize else jit(fit)
        if vectorize:
            self._fallback_fit = jit(_make_fit(
                self.f, self.df_dx, self.df_dx2, self.w0, self.max_fit_attempts
            ))

    def _latents_to_array(self, latents):
        l_x0_mat = jnp.array([latent.x0 for latent in latents])
        l_x1_mat = jnp.array([latent.x1 for latent in latents])
        l_x2_mat = jnp.array([latent.x2 for latent in latents])
        l_y0_mat = jnp.array([latent.y0 for latent in latents])
        l_y1_mat = jnp.array([latent.y1 for latent in latents])
        l_y2_mat = jnp.array([latent.y2 for latent in latents])
        return l_x0_mat, l_x1_mat, l_x2_mat, l_y0_mat, l_y1_mat, l_y2_mat

    def _solve_sequentially(self, X, callback=None):
        coefficients, successes, attempts = [], [], []
        solution = self.w0
        for i, latent in enumerate(X):
            result, count = self.min_func(
                solution,
                latent.y0, latent.x0,
                latent.y1, latent.x1,
                latent.y2, latent.x2,
            )
            solution = result.x
            if callback:
                jax.debug.callback(callback, i, solution)
            coefficients.append(solution)
            successes.append(result.success)
            attempts.append(count)
        self.success_mask = jnp.array(successes, dtype=bool)
        self.attempts = jnp.array(attempts, dtype=jnp.int32)
        return jnp.array(coefficients)

    def _solve_vectorized(self, X):
        solution = jnp.broadcast_to(self.w0, (len(X), self.w0.size))
        x0, x1, x2, y0, y1, y2 = self._latents_to_array(X)
        result, self.attempts = self.min_func(solution, y0, x0, y1, x1, y2, x2)
        self.success_mask = result.success
        return self._recover_failed(result.x, (y0, x0, y1, x1, y2, x2))

    def _recover_failed(self, coefficients, constraints):
        """Warm-start failed curves from a successful neighbor, within their budget."""
        successes = np.array(self.success_mask)
        failed = np.flatnonzero(~successes)
        if not len(failed):
            return coefficients
        successful_indices = np.flatnonzero(successes).tolist()
        counts = np.asarray(self.attempts)
        for i in failed:
            remaining = 1 + self.max_fit_attempts - int(counts[i])
            if remaining <= 0:
                continue
            # Prefer the closest successful predecessor, as in sequential solving.
            # A leading failure can use the first successful following curve.
            position = bisect_left(successful_indices, i)
            neighbor = (
                successful_indices[position - 1 if position else 0]
                if successful_indices else i
            )
            result, count = self._fallback_fit(
                coefficients[neighbor], *(values[i] for values in constraints),
                max_attempts=jnp.int32(remaining),
            )
            coefficients = coefficients.at[i].set(result.x)
            self.attempts = self.attempts.at[i].add(count)
            successes[i] = bool(result.success)
            if successes[i]:
                insort(successful_indices, int(i))
        self.success_mask = jnp.asarray(successes)
        return coefficients

    def solve(self, X, callback=None):
        """Fit curves, returning coefficients even when the retry budget is exhausted.

        After each call, ``success_mask`` contains BFGS convergence flags and
        ``attempts`` counts all minimizations per curve, including the initial fit.
        ``max_fit_attemps`` permits that many additional minimizations after failure.
        Convergence does not imply zero residual for inconsistent constraints.
        """
        if self.vectorize:
            return self._solve_vectorized(X)
        return self._solve_sequentially(X, callback)


def _make_fit(f, df_dx, df_dx2, w0, max_retries, restart_from_initial=False):
    """Build one fit with retries, shared by sequential and batched execution."""
    def fit(w, y0, x0, y1, x1, y2, x2, max_attempts=None):
        limit = 1 + max_retries if max_attempts is None else max_attempts

        def run(initial):
            return _minimize(f, df_dx, df_dx2, initial, y0, x0, y1, x1, y2, x2)

        def needs_retry(state):
            result, attempts = state
            return (~result.success) & (attempts < limit)

        def retry(state):
            result, attempts = state
            # Preserve the sequential fallback: discard a failed warm start once,
            # then continue from each failed result. Batched fits already start at w0.
            initial = jnp.where(
                restart_from_initial & (attempts == 1), w0, result.x
            )
            return run(initial), attempts + 1

        return jax.lax.while_loop(
            needs_retry, retry, (run(w), jnp.int32(1))
        )

    return fit


@partial(jit, static_argnums=(0, 1, 2))
def _minimize(f, df_dx, df_dx2, w, y0, x0, y1, x1, y2, x2):
    return minimize(
        _solve,
        w,
        method="BFGS",
        args=(
            f,
            df_dx,
            df_dx2,
            jnp.array(y0),
            jnp.array(x0),
            jnp.array(y1),
            jnp.array(x1),
            jnp.array(y2),
            jnp.array(x2),
        ),
    )


@partial(jit, static_argnums=(1, 2, 3))
def _solve(w, f, df_dx, df_dx2, y0, x0, y1, x1, y2, x2):
    px = f(w, x0)
    dp_px = df_dx(w, x1)
    dp_px2 = df_dx2(w, x2)
    return _loss(y0, y1, y2, px, dp_px, dp_px2)


@jit
def _loss(y0, y1, y2, fx, df_fx, df_fx2):
    return (
        ((fx - y0) ** 2).sum() + ((df_fx - y1) ** 2).sum() + ((df_fx2 - y2) ** 2).sum()
    )
