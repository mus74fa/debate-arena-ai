"""Agents package — exposes all four debate agents and their metadata."""

from .optimist     import run_optimist,     AVATAR as OPTIMIST_AVATAR,     NAME as OPTIMIST_NAME
from .skeptic      import run_skeptic,      AVATAR as SKEPTIC_AVATAR,      NAME as SKEPTIC_NAME
from .ethicist     import run_ethicist,     AVATAR as ETHICIST_AVATAR,     NAME as ETHICIST_NAME
from .fact_checker import run_fact_checker, AVATAR as FACT_CHECKER_AVATAR, NAME as FACT_CHECKER_NAME

# Ordered turn sequence used by the debate graph
AGENT_ORDER = [
    OPTIMIST_NAME,
    SKEPTIC_NAME,
    ETHICIST_NAME,
    FACT_CHECKER_NAME,
]

# Map name → (runner_fn, avatar)
AGENT_REGISTRY = {
    OPTIMIST_NAME:     (run_optimist,     OPTIMIST_AVATAR),
    SKEPTIC_NAME:      (run_skeptic,      SKEPTIC_AVATAR),
    ETHICIST_NAME:     (run_ethicist,     ETHICIST_AVATAR),
    FACT_CHECKER_NAME: (run_fact_checker, FACT_CHECKER_AVATAR),
}
