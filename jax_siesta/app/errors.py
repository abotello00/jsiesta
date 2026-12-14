r"""Exceptions and the warning category of the user interface.

Theory:
    A user of the ``jsiesta`` command or of ``Calculation`` must be able to tell an input that cannot be run as
    written (an error in the input), an input that asks for something jsiesta does not do (an unsupported
    feature), a calculation that ran but did not reach self-consistency, and a failure of the program itself.
    Each has its own exception class, so that scripts can catch exactly the case they handle and the command
    can map each to its exit status.

Algorithm:
    Plain exception classes. ``InputError`` derives from ``ValueError`` and ``InstallationError`` from
    ``FileNotFoundError``, so code written against the built-in exceptions keeps working.

Invariants:
    - The ``jsiesta`` command exits with status 2 for ``InputError`` and ``InstallationError``, 1 for a run
      that did not converge, 3 for ``NumericalBreakdownError`` and any other exception.
    - ``SCFConvergenceError.results`` is the ``Results`` of the run that did not converge.
    - This module imports nothing from ``jax_siesta``, so that every layer may import it.

SIESTA Mapping:
    SIESTA stops with ``die`` and a message for every one of these cases; it has no exception classes.
"""

from __future__ import annotations

from typing import Any


class JSiestaError(Exception):
    """Base class of the errors raised by the jsiesta user interface.

    Theory:
        One common base, so that ``except JSiestaError`` catches every error that jsiesta reports on purpose
        and leaves programming errors (``TypeError``, ``AttributeError``...) visible.

    Algorithm:
        A plain ``Exception`` subclass.

    Invariants:
        The message is complete without a traceback.

    SIESTA Mapping:
        ``die`` in SIESTA.
    """


class InputError(JSiestaError, ValueError):
    """The input cannot be run as written: unknown unit, malformed block, missing lattice, bad setting name.

    Theory:
        An input that is ambiguous or incomplete must stop the program before any computation, with a message
        that names the keyword, what was found and what was expected.

    Algorithm:
        Subclass of ``ValueError`` (existing ``except ValueError`` handlers still catch it).

    Invariants:
        The ``jsiesta`` command reports it without a traceback and exits with status 2.

    SIESTA Mapping:
        The ``die`` calls of ``fdf`` and of the input routines (``redata``, ``struct_init``).
    """


class UnsupportedFeatureError(InputError):
    """The input asks for SIESTA features that jsiesta does not implement, or contains likely misspelt labels.

    Theory:
        Running without a requested feature (DFT+U, an electric field, a relaxation...) gives a different
        calculation from the one the input describes, so by default it is an error. The command option
        ``--ignore-unsupported`` (``ignore_unsupported=True`` in Python) turns these errors into warnings.

    Algorithm:
        Carries the list of offending labels with a reason for each.

    Parameters:
        message: Text listing every offending label.
        labels: The offending labels as written in the input.

    Invariants:
        ``labels`` lists all offending labels of the input at once, not only the first.

    SIESTA Mapping:
        None: SIESTA implements these features.
    """

    def __init__(self, message: str, labels: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.labels = tuple(labels)


class InstallationError(JSiestaError, FileNotFoundError):
    """The compiled library (``libjsiesta_ffi``) cannot be found or loaded.

    Theory:
        The kernels of jsiesta are compiled C++; without them nothing can be computed, so the program checks
        for the library before any other work.

    Algorithm:
        Subclass of ``FileNotFoundError``.

    Invariants:
        The message says how to build the library and how to point to it (``JSIESTA_FFI_LIB``).

    SIESTA Mapping:
        None (SIESTA is one executable).
    """


class SCFConvergenceError(JSiestaError, RuntimeError):
    """The self-consistent cycle did not reach its tolerances and the caller required convergence.

    Theory:
        Energies, forces and stress of a density matrix that is not self-consistent are not the derivatives
        of anything; an optimiser that consumed them would move along a wrong direction without noticing.

    Algorithm:
        Raised by ``Calculation.run`` (``must_converge``) after the final evaluation; the partial results are
        attached.

    Parameters:
        message: Description of the failure.
        results: ``Results`` of the run that did not converge.

    Invariants:
        ``results.converged`` is false.

    SIESTA Mapping:
        ``SCF.MustConverge T``: SIESTA stops when the SCF does not converge.
    """

    def __init__(self, message: str, results: Any = None) -> None:
        super().__init__(message)
        self.results = results


class NumericalBreakdownError(JSiestaError, RuntimeError):
    """The self-consistent cycle broke down numerically (non-finite values, impossible occupations).

    Theory:
        Unlike a slow convergence, a breakdown leaves no usable state; the input or the numerical settings
        (mixing, temperature, mesh) must change.

    Algorithm:
        Raised by ``Calculation.run`` when ``run_scf`` reports ``numerical_breakdown`` or ``invalid_input``.

    Invariants:
        The ``jsiesta`` command exits with status 3.

    SIESTA Mapping:
        The ``die`` calls in SIESTA's SCF and diagonalisation routines.
    """


class JSiestaWarning(UserWarning):
    """Category of the warnings the user interface emits through ``warnings.warn``.

    Theory:
        Warnings about the input (labels not used, outputs not produced, settings that deserve attention)
        must reach a Python user who does not print the log; the standard ``warnings`` machinery does that and
        can be filtered by this category.

    Algorithm:
        A ``UserWarning`` subclass.

    Invariants:
        The same messages are stored in ``Calculation.info["warnings"]`` and in ``<label>.json``.

    SIESTA Mapping:
        The ``WARNING`` lines of a SIESTA output.
    """


__all__ = [
    "InputError",
    "InstallationError",
    "JSiestaError",
    "JSiestaWarning",
    "NumericalBreakdownError",
    "SCFConvergenceError",
    "UnsupportedFeatureError",
]
