"""Tests for telling addresses from constants by comparing the two binaries.

Each side decides on its own whether a number in an instruction is an address
and what to call it. Identical code can then read differently, because the
images are laid out independently: a constant that happens to land inside
something one side knows of, the address one past the end of an array that
each side names after whatever variable follows the array there.

The cases here come from OpenSHC, where every one of them cost a function
that is byte-identical apart from relocations its 100%.
"""

from typing import Sequence
from unittest.mock import Mock
import pytest
from reccmp.compare.asm.parse import ParseAsm
from reccmp.compare.db import EntityDb
from reccmp.compare.event import ReccmpReportProtocol
from reccmp.compare.functions import FunctionComparator, create_fixup_lookup
from reccmp.compare.lines import LinesDb
from reccmp.cvdump.types import CvdumpTypesParser
from reccmp.formats import PEImage
from reccmp.types import EntityType, ImageId
from .raw_image import RawImage

ORIG_FUNC = 0x401000
RECOMP_FUNC = 0x401100

# Matched variables. The recomp lays them out elsewhere, and what lies next to
# them differs between the images.
ORIG_ARRAY = 0x500000
RECOMP_ARRAY = 0x600000
ARRAY_SIZE = 0x100


def le32(value: int) -> bytes:
    return value.to_bytes(4, "little")


def mov_eax_imm(value: int) -> bytes:
    return b"\xb8" + le32(value)


def cmp_eax_imm(value: int) -> bytes:
    return b"\x3d" + le32(value)


def push(value: int) -> bytes:
    return b"\x68" + le32(value)


def mov_eax_mem(addr: int) -> bytes:
    return b"\xa1" + le32(addr)


def lea_ecx_esi4(disp: int) -> bytes:
    """lea ecx, [esi*4 + disp]"""
    return b"\x8d\x0c\xb5" + le32(disp)


def mov_ebx_ecx_disp(disp: int) -> bytes:
    """mov ebx, dword ptr [ecx + disp]"""
    return b"\x8b\x99" + le32(disp)


def mov_esi_edi_bl(disp: int) -> bytes:
    """mov byte ptr [esi + edi + disp], bl"""
    return b"\x88\x9c\x3e" + le32(disp)


def test_ebx_imm(value: int) -> bytes:
    """test ebx, value"""
    return b"\xf7\xc3" + le32(value)


RET = b"\xc3"

# Not a test, despite the name.
test_ebx_imm.__test__ = False  # type: ignore[attr-defined]


@pytest.fixture(name="report")
def fixture_report_mock() -> ReccmpReportProtocol:
    return Mock(spec=ReccmpReportProtocol)


def compare(
    report: ReccmpReportProtocol,
    orig_code: bytes,
    recomp_code: bytes,
    *,
    entities: Sequence[tuple[ImageId, int, dict]] = (),
    matches: Sequence[tuple[int, int]] = (),
    recomp_func: int = RECOMP_FUNC,
):
    """Compare two functions, with the array matched between the images."""
    db = EntityDb()
    with db.batch() as batch:
        for image_id, addr, code in (
            (ImageId.ORIG, ORIG_FUNC, orig_code),
            (ImageId.RECOMP, recomp_func, recomp_code),
        ):
            batch.set(
                image_id,
                addr,
                type=EntityType.FUNCTION,
                name="test",
                size=len(code),
            )
        batch.match(ORIG_FUNC, recomp_func)

        for image_id, addr in (
            (ImageId.ORIG, ORIG_ARRAY),
            (ImageId.RECOMP, RECOMP_ARRAY),
        ):
            batch.set(
                image_id, addr, type=EntityType.DATA, name="g_array", size=ARRAY_SIZE
            )
        batch.match(ORIG_ARRAY, RECOMP_ARRAY)

        for image_id, addr, values in entities:
            batch.set(image_id, addr, **values)
        for orig_addr, recomp_addr in matches:
            batch.match(orig_addr, recomp_addr)

    comparator = FunctionComparator(
        db,
        LinesDb(),
        RawImage.from_memory(orig_code, base_addr=ORIG_FUNC),
        RawImage.from_memory(recomp_code, base_addr=recomp_func),
        report,
        CvdumpTypesParser(),
    )
    (entity,) = (e for e in db.get_functions() if e.orig_addr == ORIG_FUNC)
    result = comparator.compare_function(entity)
    return (
        result,
        [text for _, text in result.diff.orig_inst],
        [text for _, text in result.diff.recomp_inst],
    )


def data(name: str, size: int = 4) -> dict:
    return {"type": EntityType.DATA, "name": name, "size": size}


def test_constant_that_lands_on_a_recomp_symbol(report: ReccmpReportProtocol):
    """0x00405130: a flag constant that falls inside a variable of the recomp
    only. The same number on both sides is a constant from the source."""
    code = test_ebx_imm(0x10300131) + RET
    result, orig, recomp = compare(
        report,
        code,
        code,
        entities=[(ImageId.RECOMP, 0x10300000, data("g_recomp_only", 0x1000))],
    )

    assert orig == ["test ebx, 0x10300131", "ret "]
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_loop_end_one_past_an_array(report: ReccmpReportProtocol):
    """0x00419780: the end of a loop over an array is the address one past it.
    Each side would name it after the variable that follows the array there,
    and those are different variables. Name both after the array."""
    orig_next, recomp_next = ORIG_ARRAY + ARRAY_SIZE, RECOMP_ARRAY + ARRAY_SIZE
    result, orig, recomp = compare(
        report,
        mov_eax_imm(ORIG_ARRAY + 0x10) + cmp_eax_imm(orig_next) + RET,
        mov_eax_imm(RECOMP_ARRAY + 0x10) + cmp_eax_imm(recomp_next) + RET,
        entities=[
            (ImageId.ORIG, orig_next, data("g_after_orig")),
            (ImageId.RECOMP, 0x700000, data("g_after_orig")),
            (ImageId.RECOMP, recomp_next, data("g_after_recomp")),
            (ImageId.ORIG, 0x900000, data("g_after_recomp")),
        ],
        matches=[(orig_next, 0x700000), (0x900000, recomp_next)],
    )

    assert orig == [
        "mov eax, g_array+16 (OFFSET)",
        "cmp eax, g_array+256 (OFFSET)",
        "ret ",
    ]
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_loop_end_past_an_array_named_on_one_side_only(
    report: ReccmpReportProtocol,
):
    """0x0052A700: the same, where nothing is known to follow the array in the
    original, so that side printed the number, and the recomp named the start
    of another variable."""
    end = ARRAY_SIZE + 4
    result, orig, recomp = compare(
        report,
        mov_eax_imm(ORIG_ARRAY) + cmp_eax_imm(ORIG_ARRAY + end) + RET,
        mov_eax_imm(RECOMP_ARRAY) + cmp_eax_imm(RECOMP_ARRAY + end) + RET,
        entities=[
            (ImageId.RECOMP, RECOMP_ARRAY + end, data("g_user_help")),
            (ImageId.ORIG, 0x900000, data("g_user_help")),
        ],
        matches=[(0x900000, RECOMP_ARRAY + end)],
    )

    assert orig[1] == "cmp eax, g_array+260 (OFFSET)"
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_array_index_minus_one(report: ReccmpReportProtocol):
    """0x004D9400: `array[i - 1]` folds into the address before the array,
    where each image has a different variable."""
    orig_prev, recomp_prev = ORIG_ARRAY - 4, RECOMP_ARRAY - 4
    result, orig, recomp = compare(
        report,
        mov_eax_mem(ORIG_ARRAY) + lea_ecx_esi4(orig_prev) + RET,
        mov_eax_mem(RECOMP_ARRAY) + lea_ecx_esi4(recomp_prev) + RET,
        entities=[
            (ImageId.ORIG, orig_prev, data("g_before_orig")),
            (ImageId.RECOMP, 0x700000, data("g_before_orig")),
            (ImageId.RECOMP, recomp_prev, data("g_before_recomp")),
            (ImageId.ORIG, 0x900000, data("g_before_recomp")),
        ],
        matches=[(orig_prev, 0x700000), (0x900000, recomp_prev)],
    )

    assert orig[1] == "lea ecx, [esi*4 + g_array-4 (OFFSET)]"
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_address_before_a_variable_inside_another(report: ReccmpReportProtocol):
    """0x00549C70: `matrix[y - 1]` lands inside the variable that precedes the
    matrix, which is a different one in each image."""
    orig_matrix, recomp_matrix = 0x530000, 0x630000
    result, orig, recomp = compare(
        report,
        mov_ebx_ecx_disp(orig_matrix - 4) + mov_ebx_ecx_disp(orig_matrix) + RET,
        mov_ebx_ecx_disp(recomp_matrix - 4) + mov_ebx_ecx_disp(recomp_matrix) + RET,
        entities=[
            (ImageId.ORIG, orig_matrix, data("g_matrix", 0x40)),
            (ImageId.RECOMP, recomp_matrix, data("g_matrix", 0x40)),
            (ImageId.ORIG, orig_matrix - 0x100, data("g_minimap", 0x100)),
            (ImageId.RECOMP, 0x700000, data("g_minimap", 0x100)),
            (ImageId.RECOMP, recomp_matrix - 0x80, data("g_modal", 0x80)),
            (ImageId.ORIG, 0x900000, data("g_modal", 0x80)),
        ],
        matches=[
            (orig_matrix, recomp_matrix),
            (orig_matrix - 0x100, 0x700000),
            (0x900000, recomp_matrix - 0x80),
        ],
    )

    assert orig[0] == "mov ebx, dword ptr [ecx + g_matrix-4 (OFFSET)]"
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_no_interior_label_without_using_the_variable(
    report: ReccmpReportProtocol,
):
    """The same offsets from a neighbour may be a coincidence of similar
    layouts. If each side says the address belongs to a different variable,
    and the function does not otherwise use the neighbour, keep the
    difference: the two sides may really access different variables."""
    orig_next, recomp_next = 0x530000, 0x630000
    result, orig, recomp = compare(
        report,
        mov_ebx_ecx_disp(orig_next - 4) + RET,
        mov_ebx_ecx_disp(recomp_next - 4) + RET,
        entities=[
            (ImageId.ORIG, orig_next, data("g_next", 0x40)),
            (ImageId.RECOMP, recomp_next, data("g_next", 0x40)),
            (ImageId.ORIG, orig_next - 0x100, data("g_one", 0x100)),
            (ImageId.RECOMP, 0x700000, data("g_one", 0x100)),
            (ImageId.RECOMP, recomp_next - 0x80, data("g_two", 0x80)),
            (ImageId.ORIG, 0x900000, data("g_two", 0x80)),
        ],
        matches=[
            (orig_next, recomp_next),
            (orig_next - 0x100, 0x700000),
            (0x900000, recomp_next - 0x80),
        ],
    )

    assert orig[0] == "mov ebx, dword ptr [ecx + g_one+252 (OFFSET)]"
    assert recomp[0] == "mov ebx, dword ptr [ecx + g_two+124 (OFFSET)]"
    assert result.match_ratio < 1.0


def test_different_strings_are_a_difference(report: ReccmpReportProtocol):
    """Two strings the same distance from a common neighbour are still two
    different strings."""
    orig_str, recomp_str = ORIG_ARRAY + 0x120, RECOMP_ARRAY + 0x120
    string = {"type": EntityType.STRING, "size": 3}
    result, orig, recomp = compare(
        report,
        push(ORIG_ARRAY) + push(orig_str) + RET,
        push(RECOMP_ARRAY) + push(recomp_str) + RET,
        entities=[
            (ImageId.ORIG, orig_str, {**string, "name": '"ab"'}),
            (ImageId.RECOMP, 0x700000, {**string, "name": '"ab"'}),
            (ImageId.RECOMP, recomp_str, {**string, "name": '"cd"'}),
            (ImageId.ORIG, 0x900000, {**string, "name": '"cd"'}),
        ],
        matches=[(orig_str, 0x700000), (0x900000, recomp_str)],
    )

    assert orig[1] == 'push "ab" (STRING)'
    assert recomp[1] == 'push "cd" (STRING)'
    assert result.match_ratio < 1.0


def test_coincident_value_elsewhere_does_not_shift_numbering(
    report: ReccmpReportProtocol,
):
    """0x0044FBF0: code addresses inside the function get placeholders. One of
    the recomp's is the very number the original uses one line earlier. That
    is no reason to read it as a constant on either side."""
    # The recomp function sits 0x20 bytes after the original, so that both its
    # own code addresses and the coincident value lie inside it.
    recomp_func = ORIG_FUNC + 0x20
    size = 0x100
    orig_code = (
        mov_eax_imm(ORIG_FUNC + 0x40)
        + mov_eax_imm(ORIG_FUNC + 0x50)
        + mov_eax_imm(ORIG_FUNC + 0x60)
        + RET
    )
    recomp_code = (
        mov_eax_imm(recomp_func + 0x40)
        + mov_eax_imm(ORIG_FUNC + 0x40)  # the coincidence
        + mov_eax_imm(recomp_func + 0x60)
        + RET
    )
    result, orig, recomp = compare(
        report,
        orig_code.ljust(size, b"\xcc"),
        recomp_code.ljust(size, b"\xcc"),
        recomp_func=recomp_func,
    )

    assert orig[:4] == [
        "mov eax, <OFFSET1>",
        "mov eax, <OFFSET2>",
        "mov eax, <OFFSET3>",
        "ret ",
    ]
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_numbering_survives_a_number_on_one_side(report: ReccmpReportProtocol):
    """When one side prints a number where the other names an address, the
    placeholders after it must still be numbered the same on both sides."""
    result, orig, recomp = compare(
        report,
        push(0x5555) + mov_eax_mem(0x520000) + RET,
        push(0x660000) + mov_eax_mem(0x670000) + RET,
        entities=[(ImageId.RECOMP, 0x660000, data("g_recomp_only"))],
    )

    assert orig == ["push 0x5555", "mov eax, dword ptr [<OFFSET2>]", "ret "]
    assert recomp == [
        "push g_recomp_only (DATA)",
        "mov eax, dword ptr [<OFFSET2>]",
        "ret ",
    ]
    assert result.match_ratio == pytest.approx(2 / 3)


def test_same_number_that_one_side_knows_as_a_function(
    report: ReccmpReportProtocol,
):
    """The displacement of an array access that happens to be the address of a
    function in the original is still the same number on both sides."""
    disp = 0x4B0000
    code = mov_esi_edi_bl(disp) + RET
    result, orig, recomp = compare(
        report,
        code,
        code,
        entities=[
            (ImageId.ORIG, disp, {"type": EntityType.FUNCTION, "name": "f", "size": 8}),
            (ImageId.RECOMP, 0x4B1000, {"type": EntityType.FUNCTION, "size": 8}),
        ],
        matches=[(disp, 0x4B1000)],
    )

    assert orig == ["mov byte ptr [esi + edi + 0x4b0000], bl", "ret "]
    assert recomp == orig
    assert result.match_ratio == 1.0


def test_same_number_for_two_different_functions(report: ReccmpReportProtocol):
    """If each side knows the number as the start of a different function,
    the code really does reference different things."""
    value = 0x4B0000
    function = {"type": EntityType.FUNCTION, "size": 8}
    code = push(value) + RET
    result, orig, recomp = compare(
        report,
        code,
        code,
        entities=[
            (ImageId.ORIG, value, {**function, "name": "f"}),
            (ImageId.RECOMP, 0x4B1000, {**function, "name": "f"}),
            (ImageId.RECOMP, value, {**function, "name": "g"}),
            (ImageId.ORIG, 0x4B2000, {**function, "name": "g"}),
        ],
        matches=[(value, 0x4B1000), (0x4B2000, value)],
    )

    assert orig == ["push f (FUNCTION)", "ret "]
    assert recomp == ["push g (FUNCTION)", "ret "]
    assert result.match_ratio < 1.0


def test_relocation_table_decides():
    """With a relocation table, an operand is an address if and only if a
    fixup in its instruction carries it, whatever the address test says."""
    code = mov_eax_imm(0x500000) + mov_eax_imm(0x500000) + cmp_eax_imm(0x500000)
    # Only the second instruction has a fixup.
    fixups = {0x1006: 0x500000}

    def lookup(addr: int, size: int) -> set[int]:
        return {v for site, v in fixups.items() if addr <= site <= addr + size - 4}

    def name_lookup(
        addr: int, exact: bool = False, indirect: bool = False
    ) -> str | None:
        # pylint: disable=unused-argument
        return "g_thing" if addr == 0x500000 else None

    p = ParseAsm(addr_test=lambda _: True, name_lookup=name_lookup, fixups=lookup)
    assert p.parse_asm(code, 0x1000) == [
        (0x1000, "mov eax, 0x500000"),
        (0x1005, "mov eax, g_thing"),
        (0x100A, "cmp eax, 0x500000"),
    ]


def test_fixup_lookup_reads_the_relocated_values():
    """The fixup lookup returns the value at each relocation site that lies
    entirely inside the instruction."""
    memory = {0x1001: 0x500000, 0x1009: 0x600000}
    image = Mock(spec=PEImage)
    image.relocations = set(memory)
    image.read = lambda addr, size: le32(memory[addr])

    lookup = create_fixup_lookup(image)
    assert lookup is not None
    assert lookup(0x1000, 5) == {0x500000}
    assert lookup(0x1005, 5) == set()
    assert lookup(0x1005, 8) == {0x600000}


def test_no_fixup_lookup_without_relocations():
    image = Mock(spec=PEImage)
    image.relocations = set()
    assert create_fixup_lookup(image) is None
    assert create_fixup_lookup(RawImage.from_memory(b"")) is None
