"""How the EMR versions of this paper's runners reproduce the prototype engine's runs.

From release 0.2.0 E3_population_sensitivity.py, E4_recurrent_parity8.py and E5_recurrence_type.py
run EMR-HyperNEAT; their published runs used the prototype engine, which release 0.1.0 ships.
The prototype engine applied three behaviors that EMR keeps as options: its level-0 variance rule
(`variance_rule: legacy`, one variance over level 0's own four weights deciding the whole level),
an extra split of the random key each generation (`extra_randkey_split: True`), and TensorNEAT's
own draw of a species' parents and elites (`neat_selection.member_parents_only: False`; from
release 0.5.0 EMR draws them from the species' own members by default).
USE_PROTOTYPE_RULE_AND_SPLIT pins all three in the configuration of every runner listed above, as
the published runs had them; set it to False to run EMR's defaults (the canonical rule, no extra
split, each species breeding from its own members). E1, E2, E7, E8 and E9 ran on EMR and pin all
three themselves.
"""

from typing import Any, Dict

#: Whether the runners pin the prototype's level-0 rule, key split and selection draw (True, as the
#: published runs had them; False runs EMR's defaults).
USE_PROTOTYPE_RULE_AND_SPLIT = True


def prototype_rule_and_split() -> Dict[str, Any]:
    """The emr_hyperneat keys of the prototype's level-0 rule and key split, or none when switched
    off."""
    if USE_PROTOTYPE_RULE_AND_SPLIT:
        return {'variance_rule': 'legacy', 'extra_randkey_split': True}
    return {}


def prototype_selection() -> Dict[str, Any]:
    """The emrhyperneat-level block of the published runs' selection draw (member_parents_only off),
    or none when switched off. It goes beside 'neat' and 'substrate', not inside emr_hyperneat."""
    if USE_PROTOTYPE_RULE_AND_SPLIT:
        return {'neat_selection': {'member_parents_only': False}}
    return {}
