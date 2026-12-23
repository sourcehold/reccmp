"""Test our detection of SEH data for PE images"""

from reccmp.formats import PEImage
from reccmp.analysis.funcinfo import (
    UnwindMapEntry,
    cookie_check_size,
    find_mov_eax_jmp_in_buffer,
    find_eh_handlers,
    find_funcinfo,
)


def test_detect_handler_overlap():
    """Must be able to match potential instructions that overlap.
    Because we are not disassembling, we don't know whether a given
    byte is the start of an instruction."""
    code = b"\xb8\x00\x00\xb8\x00\xe9\x00\x00\xe9"
    handlers = list(find_mov_eax_jmp_in_buffer(code))
    assert len(handlers) == 2


def test_funcinfo_count(binfile: PEImage):
    assert len(list(find_funcinfo(binfile))) == 1269


def test_funcinfo_exclude_noise(binfile: PEImage):
    handlers = [addr for (addr, _) in find_eh_handlers(binfile)]

    # `mov eax, -1` followed by `jmp`
    assert 0x10033FBF not in handlers


def test_funcinfo_handlers(binfile: PEImage):
    # Function "Score::DeleteScript" at 10001340.
    # The SEH handler is at 100013f5.
    matching_handlers = [
        (addr, f) for (addr, f) in find_eh_handlers(binfile) if addr == 0x100013F5
    ]

    assert len(matching_handlers) == 1

    _, funcinfo = matching_handlers[0]

    # Order does not seem to be relevant
    assert sorted(funcinfo.unwinds) == [
        UnwindMapEntry(-1, 0x100013FF),
        UnwindMapEntry(0, 0x100013ED),
    ]


# mov edx, [esp + 8]; lea eax, [edx - 0x4c]; mov ecx, [edx - 0x50]; xor ecx, eax; call ...
COOKIE_CHECK_SHORT = (
    b"\x8b\x54\x24\x08\x8d\x42\xb4\x8b\x4a\xb0\x33\xc8\xe8\x44\x57\xfe\xff"
)
# The same with 32-bit displacements.
COOKIE_CHECK_LONG = (
    b"\x8b\x54\x24\x08\x8d\x82\x30\xf7\xff\xff\x8b\x8a\x2c\xf7\xff\xff"
    b"\x33\xc8\xe8\x8a\x57\xfe\xff"
)
# add eax, 0x10; mov ecx, [edx - 4]; xor ecx, eax; call ...
SECOND_COOKIE_CHECK = b"\x83\xc0\x10\x8b\x4a\xfc\x33\xc8\xe8\x37\x57\xfe\xff"


def test_cookie_check_size():
    """The handler of a function with a guarded buffer checks the security cookie
    before it loads the FuncInfo address. The handler starts at that check."""
    assert cookie_check_size(b"") == 0
    assert cookie_check_size(b"\xc3\xcc\xcc\xcc") == 0
    assert cookie_check_size(COOKIE_CHECK_SHORT) == len(COOKIE_CHECK_SHORT)
    assert cookie_check_size(COOKIE_CHECK_LONG) == len(COOKIE_CHECK_LONG)

    # Bytes in front of the check do not belong to it.
    assert cookie_check_size(b"\xc3\xcc" + COOKIE_CHECK_LONG) == len(COOKIE_CHECK_LONG)

    # Two cookies: the buffer's and the exception frame's.
    two = COOKIE_CHECK_LONG + SECOND_COOKIE_CHECK
    assert cookie_check_size(b"\xcc" + two) == len(two)

    # The check must end where the `mov eax` begins.
    assert cookie_check_size(COOKIE_CHECK_SHORT + b"\x90") == 0
