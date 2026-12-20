"""Decide what a number in the code stands for by comparing the two binaries.

Without a relocation table, a number in an instruction may be an address or a
constant, and all one binary can say about it is whether it knows of something
at that address. That is weak evidence: a large struct or a function covers a
wide range, and any constant landing inside it looks like a pointer into it.
Worse, the two sides answer independently, so identical code can come out
different: a constant named on one side only, the address one past the end of
an array named after whatever happens to follow the array, which is a different
variable in each image.

Both binaries were compiled from (nearly) the same source, so most of their
instructions line up. Pairing each number with the one in the same place on the
other side gives the evidence that one side alone lacks:

* The same number on both sides is a constant from the source, because the two
  images are laid out independently and one variable does not have the same
  address in both. Print it as a number on both sides.
* Two different numbers are both addresses. If each is the same offset from
  one variable, matched between the images, name both after that variable and
  offset, even when the offset lies outside of it (one past the end of an
  array, or `array[-1]`).

`reconcile` collects these decisions for a second parse of both functions.
"""

import difflib
from dataclasses import dataclass, field
from typing import Callable, Iterator
from .parse import Operand, OperandKind, ParseAsm


@dataclass
class Reconciliation:
    """What to do differently on one side in the second parse."""

    constant_veto: set[int] = field(default_factory=set)
    label_override: dict[int, str] = field(default_factory=dict)
    reserve_number: set[int] = field(default_factory=set)

    def __bool__(self) -> bool:
        return bool(self.constant_veto or self.label_override or self.reserve_number)


CommonLabelFn = Callable[[int, int], str | None]
"""Given an orig value and a recomp value used in the same place, return a
label to print for both, or None. For two different values that means naming
both as the same offset from the same entity, if there is evidence for it."""

DifferentEntityFn = Callable[[int], bool]
"""Given a value used in the same place on both sides, return True if both
sides know it as the exact start of an entity and those are not the same
entity, i.e. the two sides reference different things."""


def paired_operands(
    orig: ParseAsm, recomp: ParseAsm
) -> Iterator[tuple[Operand, Operand]]:
    """Pair the numbers of the last parse of each side by position.

    The instructions are lined up by their shape alone, with every number
    masked out, so that a different address or a different decision about it
    does not stop two instructions from pairing up."""
    matcher = difflib.SequenceMatcher(
        None, orig.skeletons, recomp.skeletons, autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue

        for i, j in zip(range(i1, i2), range(j1, j2)):
            orig_ops, recomp_ops = orig.operands[i], recomp.operands[j]
            if len(orig_ops) != len(recomp_ops):
                continue

            for orig_op, recomp_op in zip(orig_ops, recomp_ops):
                if orig_op.kind == recomp_op.kind:
                    yield (orig_op, recomp_op)


def reconcile(
    orig: ParseAsm,
    recomp: ParseAsm,
    common_label: CommonLabelFn,
    different_entities: DifferentEntityFn,
) -> tuple[Reconciliation, Reconciliation]:
    """Compare the numbers each side printed in the same place and decide how
    to print them so that the same code reads the same."""
    orig_fix = Reconciliation()
    recomp_fix = Reconciliation()
    # Values we decided on, to stick with the first decision for each value.
    decided_orig: set[int] = set()
    decided_recomp: set[int] = set()
    # Whether the two functions are the same instructions, numbers aside. Only
    # then is the pairing exact enough to be trusted with the numbering.
    same_shape = orig.skeletons == recomp.skeletons

    def decide(orig_value: int, recomp_value: int):
        decided_orig.add(orig_value)
        decided_recomp.add(recomp_value)

    for orig_op, recomp_op in paired_operands(orig, recomp):
        if orig_op.text == recomp_op.text:
            continue

        if orig_op.value in decided_orig or recomp_op.value in decided_recomp:
            continue

        if orig_op.value == recomp_op.value:
            # A memory operand is an address whatever its value: reading the
            # same absolute address in both images is a difference worth
            # reporting. Likewise if the two sides name different entities.
            if orig_op.kind == OperandKind.MEMORY or different_entities(orig_op.value):
                continue

            # Otherwise it should read the same on both sides: by a name that
            # only one side knows, or as the number.
            label = common_label(orig_op.value, recomp_op.value)
            if label is not None:
                orig_fix.label_override[orig_op.value] = label
                recomp_fix.label_override[recomp_op.value] = label
            else:
                orig_fix.constant_veto.add(orig_op.value)
                recomp_fix.constant_veto.add(recomp_op.value)
            decide(orig_op.value, recomp_op.value)
            continue

        label = common_label(orig_op.value, recomp_op.value)
        if label is not None:
            orig_fix.label_override[orig_op.value] = label
            recomp_fix.label_override[recomp_op.value] = label
            decide(orig_op.value, recomp_op.value)
            continue

        # A real difference, or one we cannot explain. Either way it should
        # not shift the placeholder numbers of every address that follows.
        if not same_shape:
            continue

        if recomp_op.numbered and not orig_op.numbered:
            orig_fix.reserve_number.add(orig_op.value)
            decide(orig_op.value, recomp_op.value)
        elif orig_op.numbered and not recomp_op.numbered:
            recomp_fix.reserve_number.add(recomp_op.value)
            decide(orig_op.value, recomp_op.value)

    return (orig_fix, recomp_fix)
