"""Figure 3 BBS signatures over BLS12-381.

This module implements the four algorithms in Figure 3 of "Revisiting BBS":

* BBS.Setup
* BBS.KG
* BBS.Sign
* BBS.Ver

The paper writes G1 and G2 multiplicatively.  py_ecc represents elliptic-curve
groups additively, so a paper expression such as g^a is implemented as scalar
multiplication of a point, and products in G1/G2 are implemented as point
addition.
"""

from __future__ import annotations

from dataclasses import dataclass
import secrets
from typing import Callable, Sequence, Tuple

from py_ecc.optimized_bls12_381 import (
    G1,
    G2,
    Z1,
    Z2,
    add,
    b,
    b2,
    curve_order,
    eq,
    is_on_curve,
    multiply,
    pairing,
)

Scalar = int
RandBelow = Callable[[int], int]

# py_ecc uses Jacobian points internally.  Keeping these aliases broad avoids
# depending on private py_ecc field classes in public annotations.
G1Point = Tuple[object, object, object]
G2Point = Tuple[object, object, object]


@dataclass(frozen=True)
class BBSParams:
    """Public parameters par = (p, g1, h1, g2, G1, G2, GT, e)."""

    p: int
    ell: int
    g1: G1Point
    h1: Tuple[G1Point, ...]
    g2: G2Point


@dataclass(frozen=True)
class BBSKeyPair:
    """Key pair returned by BBS.KG."""

    sk: Scalar
    vk: G2Point


@dataclass(frozen=True)
class BBSSignature:
    """Short BBS signature sigma = (A, e)."""

    A: G1Point
    e: Scalar


def setup(ell: int, randbelow: RandBelow = secrets.randbelow) -> BBSParams:
    """BBS.Setup(1^lambda), specialized to BLS12-381.

    Args:
        ell: Fixed message length.  Messages are vectors in Z_p^ell.
        randbelow: Random sampler compatible with secrets.randbelow.  It is
            injectable so tests can be deterministic.
    """

    if not isinstance(ell, int) or ell < 1:
        raise ValueError("ell must be an integer >= 1")

    g1 = multiply(G1, _sample_nonzero_scalar(randbelow))
    h1 = tuple(multiply(G1, _sample_nonzero_scalar(randbelow)) for _ in range(ell))
    g2 = multiply(G2, _sample_nonzero_scalar(randbelow))
    return BBSParams(p=curve_order, ell=ell, g1=g1, h1=h1, g2=g2)


def kg(params: BBSParams, randbelow: RandBelow = secrets.randbelow) -> BBSKeyPair:
    """BBS.KG(par)."""

    _validate_params(params)
    x = _sample_scalar(randbelow)
    x2 = multiply(params.g2, x)
    return BBSKeyPair(sk=x, vk=x2)


def keygen(params: BBSParams, randbelow: RandBelow = secrets.randbelow) -> BBSKeyPair:
    """Alias for BBS.KG with a more Pythonic name."""

    return kg(params, randbelow)


def sign(
    params: BBSParams,
    sk: Scalar,
    message: Sequence[Scalar],
    randbelow: RandBelow = secrets.randbelow,
    max_attempts: int = 128,
) -> BBSSignature:
    """BBS.Sign(sk = x, m).

    The paper notes the negligible event x + e = 0, where inversion fails.  This
    implementation resamples e in that event so every returned signature verifies.
    """

    _validate_params(params)
    x = _validate_scalar(sk, "sk")
    msg = _validate_message(params, message)
    c = _commit_validated(params, msg)

    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be an integer >= 1")

    for _ in range(max_attempts):
        e = _sample_scalar(randbelow)
        denominator = (x + e) % params.p
        if denominator != 0:
            inverse = pow(denominator, -1, params.p)
            return BBSSignature(A=multiply(c, inverse), e=e)

    raise RuntimeError("failed to sample e with x + e != 0")


def verify(
    params: BBSParams,
    vk: G2Point,
    message: Sequence[Scalar],
    signature: BBSSignature,
) -> bool:
    """BBS.Ver(vk, m, sigma = (A, e))."""

    _validate_params(params)
    msg = _validate_message(params, message)
    if not isinstance(signature, BBSSignature):
        raise TypeError("signature must be a BBSSignature")
    e = _validate_scalar(signature.e, "signature.e")

    if not _is_subgroup_g1(signature.A) or not _is_subgroup_g2(vk):
        return False

    c = _commit_validated(params, msg)
    g2_e_vk = add(multiply(params.g2, e), vk)

    # py_ecc's pairing argument order is pairing(G2, G1), whereas the paper
    # writes e(G1, G2).
    return pairing(g2_e_vk, signature.A) == pairing(params.g2, c)


def commit(params: BBSParams, message: Sequence[Scalar]) -> G1Point:
    """Compute C = g1 * product_i h1[i]^message[i] in Figure 3."""

    _validate_params(params)
    msg = _validate_message(params, message)
    return _commit_validated(params, msg)


def _commit_validated(params: BBSParams, message: Tuple[Scalar, ...]) -> G1Point:
    acc = params.g1
    for h_i, m_i in zip(params.h1, message):
        acc = add(acc, multiply(h_i, m_i))
    return acc


def _sample_scalar(randbelow: RandBelow) -> Scalar:
    value = randbelow(curve_order)
    return _validate_scalar(value, "sampled scalar")


def _sample_nonzero_scalar(randbelow: RandBelow) -> Scalar:
    value = randbelow(curve_order - 1) + 1
    return _validate_scalar(value, "sampled nonzero scalar")


def _validate_scalar(value: object, name: str) -> Scalar:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int in Z_p")
    if value < 0 or value >= curve_order:
        raise ValueError(f"{name} must satisfy 0 <= {name} < p")
    return value


def _validate_message(params: BBSParams, message: Sequence[Scalar]) -> Tuple[Scalar, ...]:
    if isinstance(message, (bytes, bytearray, str)):
        raise TypeError("message must be a sequence of scalar integers")
    msg = tuple(message)
    if len(msg) != params.ell:
        raise ValueError(f"message length must be ell={params.ell}")
    return tuple(_validate_scalar(m_i, f"message[{i}]") for i, m_i in enumerate(msg))


def _validate_params(params: BBSParams) -> None:
    if not isinstance(params, BBSParams):
        raise TypeError("params must be BBSParams")
    if params.p != curve_order:
        raise ValueError("params.p must be the BLS12-381 scalar field order")
    if params.ell < 1 or len(params.h1) != params.ell:
        raise ValueError("params.h1 length must equal params.ell >= 1")
    if not _is_subgroup_g1(params.g1):
        raise ValueError("params.g1 must be a G1 subgroup point")
    if any(not _is_subgroup_g1(h_i) for h_i in params.h1):
        raise ValueError("every params.h1 entry must be a G1 subgroup point")
    if not _is_subgroup_g2(params.g2):
        raise ValueError("params.g2 must be a G2 subgroup point")


def _is_subgroup_g1(point: object) -> bool:
    try:
        return is_on_curve(point, b) and eq(multiply(point, curve_order), Z1)
    except (TypeError, ValueError, AttributeError):
        return False


def _is_subgroup_g2(point: object) -> bool:
    try:
        return is_on_curve(point, b2) and eq(multiply(point, curve_order), Z2)
    except (TypeError, ValueError, AttributeError):
        return False
