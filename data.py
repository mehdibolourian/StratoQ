"""Network entities shared by the experiments."""

from dataclasses import dataclass


@dataclass(eq=False)
class demand:
    K_REQ: list  # bits/s per time slot
    n1: object
    n2: object


@dataclass(eq=False)
class gs:
    lg: float
    la: float
    N_RX: int
    N_TX: int
    A_MAX: float
    tag: str | None = None


@dataclass(eq=False)
class hap:
    lg: list
    la: list
    H: list  # km per time slot
    N_RX: int
    N_TX: int
    A_MAX: float
    tag: str | None = None


@dataclass(eq=False)
class link:
    n1: object
    n2: object
    V: list
    W: list
    K_MAX: list  # bits/s per time slot


@dataclass(eq=False)
class system:
    T: range
    THETA: int  # seconds per time slot
    G: object = None
