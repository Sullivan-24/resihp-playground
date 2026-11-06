"""Method registry and the top-level entry point used by tests and the web backend."""

from __future__ import annotations

from .methods.adaptra import Adaptra
from .methods.base import Method, MethodResult, run_method
from .methods.greyhound import Greyhound, GreyhoundOracle
from .methods.oobleck import Oobleck, StrengthenedOobleck
from .methods.recycle import ReCycle, StrengthenedReCycle
from .methods.reference import FaultFree, NoMitigation
from .methods.resihp import ResiHP
from .spec import Scenario

METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        ResiHP(),
        Greyhound(),
        GreyhoundOracle(),
        ReCycle(),
        StrengthenedReCycle(),
        Oobleck(),
        StrengthenedOobleck(),
        Adaptra(),
        NoMitigation(),
        FaultFree(),
    )
}

DEFAULT_METHODS = [
    "resihp",
    "greyhound",
    "recycle",
    "recycle_plus",
    "oobleck",
    "oobleck_plus",
    "adaptra",
    "no_mitigation",
    "fault_free",
]


def run(scenario: Scenario, methods: list[str] | None = None) -> dict[str, MethodResult]:
    names = methods or DEFAULT_METHODS
    return {name: run_method(METHODS[name], scenario) for name in names}
