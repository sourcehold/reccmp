from dataclasses import dataclass, field
from functools import cache
import bisect
import struct
from itertools import pairwise
from typing import Callable, Iterator
from reccmp.compare.lines import LinesDb
from reccmp.compare.pinned_sequences import SequenceMatcherWithPins
from reccmp.compare.asm.fixes import assert_fixup, find_effective_match
from reccmp.compare.asm.pairing import Reconciliation, reconcile
from reccmp.compare.asm.parse import AsmExcerpt, FixupLookupProtocol, ParseAsm
from reccmp.compare.asm.call_wrappers import (
    ignore_call_targets,
    numbers_in_name,
    resolve_wrapped_calls,
)
from reccmp.compare.asm.equivalence import (
    CalleeInfo,
    analyze_callee,
    find_semantic_match,
    return_kind_from_symbol,
)
from reccmp.compare.asm.locals import FunctionLocals, annotate_locals
from reccmp.compare.asm.security_cookie import ignore_security_cookie
from reccmp.compare.asm.replacement import (
    create_name_lookup,
    offset_label,
)
from reccmp.compare.db import EntityDb, ReccmpEntity, ReccmpMatch
from reccmp.compare.diff import EntityCompareResult, RawDiffOutput
from reccmp.compare.event import ReccmpEvent, ReccmpReportProtocol
from reccmp.cvdump.types import CvdumpTypesParser
from reccmp.formats.exceptions import (
    InvalidVirtualAddressError,
    InvalidVirtualReadError,
)
from reccmp.formats import Image, PEImage
from reccmp.types import EntityType, ImageId


def has_asserts(image: Image) -> bool:
    if isinstance(image, PEImage):
        return image.is_debug

    return False


def create_valid_addr_lookup(
    db: EntityDb,
    image_id: ImageId,
    bin_file: Image,
) -> Callable[[int], bool]:
    """
    Function generator for a lookup whether an address from a call is valid
    (either a relocation or pointing to something else we know, like a global variable)
    """
    assert image_id in (ImageId.ORIG, ImageId.RECOMP), "Invalid image id"

    @cache
    def lookup(addr: int) -> bool:
        # Check if in relocation table
        if addr > bin_file.imagebase and bin_file.is_relocated_addr(addr):
            return True

        return db.intersects(image_id, addr)

    return lookup


def create_fixup_lookup(bin_file: Image) -> FixupLookupProtocol | None:
    """Function generator for the addresses held by an instruction according to
    the relocation table of the image. Returns None if the image has none:
    an executable linked with /FIXED, for example."""
    if not isinstance(bin_file, PEImage):
        return None

    sites = sorted(bin_file.relocations)
    if not sites:
        return None

    def lookup(addr: int, size: int) -> frozenset[int]:
        # A fixup patches four bytes, all of which lie inside the instruction.
        i = bisect.bisect_left(sites, addr)
        j = bisect.bisect_right(sites, addr + size - 4)
        values = set()
        for site in sites[i:j]:
            try:
                (value,) = struct.unpack("<L", bin_file.read(site, 4))
            except (InvalidVirtualAddressError, InvalidVirtualReadError):
                continue
            values.add(value)

        return frozenset(values)

    return lookup


# How many entities either side of an address to try as the base of an
# interior pointer, and how far outside of that entity the pointer may lie.
INTERIOR_POINTER_NEIGHBOURS = 8
INTERIOR_POINTER_SLACK = 0x1000

# Entities whose name is their contents.
NAMED_BY_VALUE = (EntityType.STRING, EntityType.WIDECHAR, EntityType.FLOAT)


def create_bin_lookup(bin_file: Image) -> Callable[[int], int | None]:
    """Function generator to read a pointer from the bin file"""

    def lookup(addr: int) -> int | None:
        try:
            (ptr,) = struct.unpack("<L", bin_file.read(addr, 4))
            return ptr
        except (struct.error, InvalidVirtualAddressError, InvalidVirtualReadError):
            return None

    return lookup


@dataclass
class CallComparisonOptions:
    """Options to deal with instructions that cannot match by construction:
    calls to original functions that are routed through a wrapper (resolver)
    function, and compiler-generated references to the stack security cookie."""

    resolve_wrapped_calls: bool = False
    """If the name of a recomp call target embeds the original address of one of
    the call targets in the original function, treat the two calls as equal.
    Applies to tail calls (a 5-byte JMP to the function) as well."""

    ignore_call_targets: bool = False
    """Replace the target of every CALL with a placeholder on both sides so that
    call targets never contribute to the diff."""

    ignore_security_cookie: bool = False
    """Replace the MSVC stack security cookie global and the cookie check
    function with a placeholder on both sides, so that the `/GS` prologue and
    epilogue of a function never contribute to the diff."""

    semantic_match: bool = False
    """When the diff is not 100% and the register-swap check does not explain
    it, execute both functions symbolically and report an effective match if
    they read and write the same memory, make the same calls with the same
    arguments, branch on the same conditions and return the same values. This
    accepts differences in register allocation, stack slot assignment,
    instruction order and block layout that do not change what the function does."""


@dataclass
class FunctionComparator:
    # pylint: disable=too-many-instance-attributes
    db: EntityDb
    lines_db: LinesDb
    orig_bin: Image
    recomp_bin: Image
    report: ReccmpReportProtocol
    types: CvdumpTypesParser
    is_32bit: bool = True
    call_options: CallComparisonOptions = field(default_factory=CallComparisonOptions)
    locals_db: dict[int, FunctionLocals] = field(default_factory=dict)
    """Where the locals and parameters of each recomp function live, keyed by
    the recomp address of the function. Used to name them in the diff output."""
    callee_memo: dict[int, CalleeInfo] = field(default_factory=dict)
    """The calling convention of each original function called, for `semantic_match`."""
    _orig_operand_values: set[int] = field(default_factory=set)
    """The numbers in the orig function being compared, see `_common_label`."""

    def __post_init__(self):
        self.orig_sanitize = ParseAsm(
            addr_test=create_valid_addr_lookup(self.db, ImageId.ORIG, self.orig_bin),
            name_lookup=create_name_lookup(
                self.db,
                ImageId.ORIG,
                create_bin_lookup(self.orig_bin),
                self.types.get_name_for_offset,
            ),
            is_32bit=self.is_32bit,
            fixups=create_fixup_lookup(self.orig_bin),
        )
        self.recomp_sanitize = ParseAsm(
            addr_test=create_valid_addr_lookup(
                self.db, ImageId.RECOMP, self.recomp_bin
            ),
            name_lookup=create_name_lookup(
                self.db,
                ImageId.RECOMP,
                create_bin_lookup(self.recomp_bin),
                self.types.get_name_for_offset,
            ),
            is_32bit=self.is_32bit,
            fixups=create_fixup_lookup(self.recomp_bin),
        )

    def _entity_at(
        self, img: ImageId, addr: int, exact: bool = True
    ) -> ReccmpEntity | None:
        """The entity that starts at the address or, if not exact, the one
        that contains it."""
        entity = self.db.get(img, addr, exact=exact)
        if entity is None or entity.entity_type == EntityType.LINE:
            return None

        base = entity.addr(img)
        if base is None or (addr != base and addr - base >= entity.any_size(img)):
            return None

        return entity

    def _unshared_name(self, orig_value: int, recomp_value: int) -> str | None:
        """A name that only one side has for the address, if it has one:
        an entity the database knows in that image alone."""
        for img, value, exact in (
            (ImageId.RECOMP, recomp_value, True),
            (ImageId.ORIG, orig_value, True),
            (ImageId.RECOMP, recomp_value, False),
            (ImageId.ORIG, orig_value, False),
        ):
            entity = self._entity_at(img, value, exact=exact)
            if entity is None or entity.matched:
                continue

            sanitize = (
                self.recomp_sanitize if img == ImageId.RECOMP else self.orig_sanitize
            )
            if (name := sanitize.lookup(value, exact=exact)) is not None:
                return name

        return None

    def _common_label(self, orig_value: int, recomp_value: int) -> str | None:
        """A label for two addresses used in the same place, if the evidence
        says they are the same thing, or None.

        For two different addresses, the evidence is that both are the same
        offset from one matched entity near them. This is how a pointer one
        past the end of an array, or before its start, gets the same name on
        both sides. Each side on its own would name it after whatever variable
        follows or precedes the array in that image, and those differ.

        For the same address on both sides there is nothing to establish; we
        only look for a better text for it than the number."""
        if orig_value == recomp_value:
            for img in (ImageId.RECOMP, ImageId.ORIG):
                entity = self._entity_at(img, orig_value)
                if entity is not None and not entity.matched:
                    return entity.match_name()
            return None

        # What each side's database says the address is.
        known = [
            (value, entity)
            for img, value in (
                (ImageId.ORIG, orig_value),
                (ImageId.RECOMP, recomp_value),
            )
            if (entity := self._entity_at(img, value, exact=False)) is not None
            and entity.matched
        ]
        # A string or a float is what its contents say. Nobody takes the
        # address past the end of one, so a different one on the other side
        # is a real difference.
        if any(
            entity.entity_type in NAMED_BY_VALUE
            and value in (entity.orig_addr, entity.recomp_addr)
            for value, entity in known
        ):
            return None

        candidates: list[tuple[tuple[int, int], ReccmpEntity, int]] = []
        for entity in self.db.neighbours(
            ImageId.ORIG, orig_value, INTERIOR_POINTER_NEIGHBOURS
        ):
            if (
                entity.entity_type == EntityType.LINE
                or entity.orig_addr is None
                or entity.recomp_addr is None
            ):
                continue

            offset = orig_value - entity.orig_addr
            if entity.recomp_addr + offset != recomp_value:
                continue

            size = max(entity.any_size(ImageId.ORIG), entity.any_size(ImageId.RECOMP))
            if not -INTERIOR_POINTER_SLACK <= offset < size + INTERIOR_POINTER_SLACK:
                continue

            # If either side's database says the address belongs to another
            # matched entity, the code may well mean that one, and the equal
            # offsets may be a coincidence of similar layouts. Then only take
            # the address as one past the end (or before the start) of this
            # entity if the function also uses the entity itself, as a loop
            # over an array does.
            key = (entity.orig_addr, entity.recomp_addr)
            if any((k.orig_addr, k.recomp_addr) != key for _, k in known) and not any(
                entity.orig_addr <= value < entity.orig_addr + size
                for value in self._orig_operand_values
            ):
                continue

            # Prefer an entity that contains the address, then the nearest.
            rank = (0 if 0 <= offset < size else 1, abs(offset))
            candidates.append((rank, entity, offset))

        if not candidates:
            return None

        _, entity, offset = min(candidates, key=lambda candidate: candidate[0])
        if offset != 0:
            # The two addresses are the same thing. If one side knows that
            # thing by a name the other side lacks, use it: `_iob` reads
            # better than `__getvalueindex+300`.
            if (name := self._unshared_name(orig_value, recomp_value)) is not None:
                return name

        return offset_label(
            entity, offset, ImageId.ORIG, self.types.get_name_for_offset
        )

    def _names_different_entities(self, value: int) -> bool:
        """Does a value used in the same place on both sides stand for two
        different things? Only if each side knows it as the exact start of an
        entity and the two are not the same entity. Anything less is weaker
        than the evidence that the code holds the same number on both sides:
        the two images are laid out independently, so a reference to the same
        thing would differ."""
        orig = self.db.get(ImageId.ORIG, value, exact=True)
        recomp = self.db.get(ImageId.RECOMP, value, exact=True)
        if orig is None or recomp is None:
            return False

        if EntityType.LINE in (orig.entity_type, recomp.entity_type):
            return False

        return (orig.matched and orig.recomp_addr != value) or (
            recomp.matched and recomp.orig_addr != value
        )

    def _read_orig(self, addr: int, size: int) -> bytes | None:
        try:
            return self.orig_bin.read(addr, size)
        except (InvalidVirtualAddressError, InvalidVirtualReadError):
            return None

    def _tail_call_name(self, img: ImageId, addr: int) -> str | None:
        """Name the target of a tail call (a JMP out of the function) so that both
        sides agree: by the original address of the function it lands in. None
        when the database does not know the target."""
        if img == ImageId.ORIG:
            return f"orig:{addr:#x}" if self.db.get(ImageId.ORIG, addr) else None
        entity = self.db.get(ImageId.RECOMP, addr)
        if entity is None:
            return None
        if entity.orig_addr is not None:
            return f"orig:{entity.orig_addr:#x}"
        if self.call_options.resolve_wrapped_calls and entity.name is not None:
            for value in numbers_in_name(entity.name):
                target = self.db.get(ImageId.ORIG, value)
                if target is not None and target.entity_type in (
                    EntityType.FUNCTION,
                    EntityType.THUNK,
                ):
                    return f"orig:{value:#x}"
        return None

    def _is_semantic_match(
        self, match: ReccmpMatch, orig: AsmExcerpt, recomp: AsmExcerpt
    ) -> bool:
        # Both sides name a call target with the same text when it is the same
        # function, so its calling convention can be read off the original binary.
        by_text = {text: addr for addr, text in self.orig_sanitize.call_targets.items()}

        def callee(text: str) -> CalleeInfo | None:
            addr = by_text.get(text)
            if addr is None:
                return None
            return analyze_callee(self._read_orig, addr, self.callee_memo)

        def names(sanitize: ParseAsm) -> dict[str, int]:
            return {text: addr for addr, text in sanitize.replacements.items()}

        ok, _ = find_semantic_match(
            orig,
            recomp,
            callee=callee,
            orig_names=names(self.orig_sanitize),
            recomp_names=names(self.recomp_sanitize),
            tail_name=self._tail_call_name,
            returns=return_kind_from_symbol(match.get("symbol")),
        )
        return ok

    def _source_ref_of_recomp_addr(self, recomp_addr: int | None) -> str | None:
        if recomp_addr is None:
            return None
        path_line_pair = self.lines_db.find_line_of_recomp_address(recomp_addr)
        if path_line_pair is None:
            return None
        return f"{path_line_pair[0].name}:{path_line_pair[1]}"

    def compare_function(self, match: ReccmpMatch) -> EntityCompareResult:
        # Detect when the recomp function size would cause us to read
        # enough bytes from the original function that we cross into
        # the next annotated function.
        orig_size = match.size(ImageId.ORIG)
        recomp_size = match.size(ImageId.RECOMP)

        if orig_size is None:
            assert recomp_size is not None
            orig_max = match.max_size(ImageId.ORIG)
            if orig_max is not None:
                orig_size = min(orig_max, recomp_size)
            else:
                orig_size = recomp_size

        assert orig_size is not None and recomp_size is not None

        orig_raw = self.orig_bin.read(match.orig_addr, orig_size)
        recomp_raw = self.recomp_bin.read(match.recomp_addr, recomp_size)

        # It's unlikely that a function other than an adjuster thunk would
        # start with a SUB instruction, so alert to a possible wrong
        # annotation here.
        # There's probably a better place to do this, but we're reading
        # the function bytes here already.
        try:
            if orig_raw[0] == 0x2B and recomp_raw[0] != 0x2B:
                self.report(
                    ReccmpEvent.GENERAL_WARNING,
                    match.orig_addr,
                    f"Possible thunk ({match.name})",
                )
        except IndexError:
            pass

        orig_combined = self.orig_sanitize.parse_asm(orig_raw, match.orig_addr)
        recomp_combined = self.recomp_sanitize.parse_asm(recomp_raw, match.recomp_addr)

        # Each side decided on its own whether a number is an address and what
        # to call it. Where the two disagree about the numbers in the same
        # place, settle it by comparing them (see pairing.py) and read both
        # functions again. Only a function with such a disagreement pays for it.
        if [text for _, text in orig_combined] != [text for _, text in recomp_combined]:
            self._orig_operand_values = {
                op.value for ops in self.orig_sanitize.operands for op in ops
            }
            orig_fix, recomp_fix = reconcile(
                self.orig_sanitize,
                self.recomp_sanitize,
                self._common_label,
                self._names_different_entities,
            )
        else:
            orig_fix, recomp_fix = Reconciliation(), Reconciliation()

        if orig_fix or recomp_fix:
            orig_combined = self.orig_sanitize.parse_asm(
                orig_raw,
                match.orig_addr,
                constant_veto=orig_fix.constant_veto,
                label_override=orig_fix.label_override,
                reserve_number=orig_fix.reserve_number,
            )
            recomp_combined = self.recomp_sanitize.parse_asm(
                recomp_raw,
                match.recomp_addr,
                constant_veto=recomp_fix.constant_veto,
                label_override=recomp_fix.label_override,
                reserve_number=recomp_fix.reserve_number,
            )

        # Check for assert calls only if we expect to find them
        if has_asserts(self.orig_bin):
            assert_fixup(orig_combined)

        if has_asserts(self.recomp_bin):
            assert_fixup(recomp_combined)

        orig_combined, recomp_combined = self._normalize_asm(
            orig_combined, recomp_combined
        )

        line_annotations = self._collect_line_annotations(recomp_combined)

        split_points = self._compute_split_points(
            orig_combined, recomp_combined, line_annotations
        )

        result = self._compare_function_assembly(
            orig_combined,
            recomp_combined,
            split_points,
            self.locals_db.get(match.recomp_addr),
        )

        if (
            self.call_options.semantic_match
            and result.match_ratio != 1.0
            and not result.is_effective_match
            and self._is_semantic_match(match, orig_combined, recomp_combined)
        ):
            result.is_effective_match = True

        return result

    def _normalize_asm(
        self, orig: AsmExcerpt, recomp: AsmExcerpt
    ) -> tuple[AsmExcerpt, AsmExcerpt]:
        """Apply the configured normalization to the asm of both binaries."""
        if self.call_options.ignore_security_cookie:
            orig = ignore_security_cookie(orig, self.orig_sanitize.replacement_names())
            recomp = ignore_security_cookie(
                recomp, self.recomp_sanitize.replacement_names()
            )

        if self.call_options.ignore_call_targets:
            return (
                ignore_call_targets(orig, self.orig_sanitize.replacement_names()),
                ignore_call_targets(recomp, self.recomp_sanitize.replacement_names()),
            )

        if self.call_options.resolve_wrapped_calls:
            return (
                orig,
                resolve_wrapped_calls(
                    recomp,
                    self.orig_sanitize.call_targets,
                    self.orig_sanitize.jump_targets,
                ),
            )

        return (orig, recomp)

    @staticmethod
    def _print_recomp_instruction(
        instruction: str, *, source_ref: str | None, is_pinned: bool
    ) -> str:
        match source_ref, is_pinned:
            case None, _:
                # cannot be pinned if it has no source reference
                return instruction
            case source_ref_str, False:
                return f"{instruction} \t({source_ref_str})"
            case source_ref_str, True:
                return f"{instruction} \t({source_ref_str}, pinned)"
            case _:
                # Unreachable, but mypy doesn't understand
                assert False

    def _compare_function_assembly(
        self,
        orig: AsmExcerpt,
        recomp: AsmExcerpt,
        split_points: list[tuple[int, int]],
        locals_: FunctionLocals | None = None,
    ) -> EntityCompareResult:
        # Detach addresses from asm lines for the text diff.
        orig_asm = [x[1] for x in orig]
        recomp_asm = [x[1] for x in recomp]

        diff = SequenceMatcherWithPins(orig_asm, recomp_asm, split_points)

        if diff.ratio() != 1.0:
            # Check whether we can resolve register swaps which are actually
            # perfect matches modulo compiler entropy.
            is_effective = find_effective_match(
                diff.get_opcodes(), orig_asm, recomp_asm
            )
        else:
            is_effective = False

        # Convert the addresses to hex string for the diff output
        orig_for_printing = [
            (hex(addr) if addr is not None else "", instr) for addr, instr in orig
        ]

        # Name the locals and parameters for the reader. This is done after the
        # diff so that it cannot change the match percentage: the original
        # binary has no PDB, so these names exist on the recomp side only.
        recomp_annotated = (
            annotate_locals(recomp, locals_) if locals_ is not None else recomp
        )

        recomp_for_printing = [
            (
                hex(addr) if addr is not None else "",
                self._print_recomp_instruction(
                    instruction,
                    source_ref=self._source_ref_of_recomp_addr(addr),
                    is_pinned=any(
                        recomp_addr == line_index for _, recomp_addr in split_points
                    ),
                ),
            )
            for line_index, (addr, instruction) in enumerate(recomp_annotated)
        ]

        return EntityCompareResult(
            diff=RawDiffOutput(
                codes=diff.get_opcodes(),
                orig_inst=orig_for_printing,
                recomp_inst=recomp_for_printing,
            ),
            is_effective_match=is_effective,
            match_ratio=diff.ratio(),
        )

    def _collect_line_annotations(self, recomp: AsmExcerpt) -> list[ReccmpMatch]:
        """
        Finds all `// LINE:` annotations within the given function
        and drops any whose order is not consistent between original and recomp.
        """
        if len(recomp) == 0:
            return []

        recomp_start_addr = recomp[0][0]
        recomp_end_addr = recomp[-1][0]
        assert recomp_start_addr is not None and recomp_end_addr is not None
        line_annotations = self.db.get_lines_in_recomp_range(
            recomp_start_addr, recomp_end_addr
        )

        # This is a naive/greedy algorithm to remove the non-monotonous entries.
        # There likely is a "better" way to do this, in the sense that the smallest number
        # of entries is removed.
        line_annotations_monotonous: list[ReccmpMatch] = []
        last_address = 0
        for sync_point in line_annotations:
            if sync_point.recomp_addr > last_address:
                line_annotations_monotonous.append(sync_point)
                last_address = sync_point.recomp_addr
            else:
                self.report(
                    ReccmpEvent.WRONG_ORDER,
                    sync_point.orig_addr,
                    f"Line annotation '{sync_point.name}' is out of order relative to other line annotations.",
                )

        return line_annotations_monotonous

    def _split_code_on_line_annotations(
        self,
        orig_combined: AsmExcerpt,
        recomp_combined: AsmExcerpt,
        line_annotations: list[ReccmpMatch],
    ) -> Iterator[tuple[AsmExcerpt, AsmExcerpt]]:
        """
        For each given `// LINE:` annotation, splits the code into the part before,
        the annotated line, and the part after it.
        """
        split_points = self._compute_split_points(
            orig_combined, recomp_combined, line_annotations
        )

        for (orig_start, recomp_start), (orig_end, recomp_end) in pairwise(
            split_points
        ):
            yield (
                orig_combined[orig_start:orig_end],
                recomp_combined[recomp_start:recomp_end],
            )

    def _compute_split_points(
        self, orig: AsmExcerpt, recomp: AsmExcerpt, line_annotations: list[ReccmpMatch]
    ) -> list[tuple[int, int]]:
        """
        Computes the index pairs into `orig` and `recomp`
        that correspond to the line annotations given in `line_annotations`.
        """
        split_points: list[tuple[int, int]] = []

        for line_annotation in line_annotations:
            orig_split_index = next(
                (
                    i
                    for i, entry in enumerate(orig)
                    if entry[0] == line_annotation.orig_addr
                ),
                None,
            )
            if orig_split_index is None:
                self.report(
                    ReccmpEvent.NO_MATCH,
                    line_annotation.orig_addr,
                    "Found no code line corresponding to this original address",
                )
                continue

            recomp_split_index = next(
                (
                    i
                    for i, entry in enumerate(recomp)
                    if entry[0] == line_annotation.recomp_addr
                ),
                None,
            )
            if recomp_split_index is None:
                self.report(
                    ReccmpEvent.NO_MATCH,
                    line_annotation.orig_addr,
                    f"Found no code line corresponding to recomp address {hex(line_annotation.recomp_addr)}. Recompilation may fix this problem.",
                )
                continue

            split_points.append((orig_split_index, recomp_split_index))
            split_points.append((orig_split_index + 1, recomp_split_index + 1))

        return split_points
