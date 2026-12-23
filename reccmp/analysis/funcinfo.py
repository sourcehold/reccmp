"""Parsing SEH (Structured Exception Handling) data.
https://www.openrce.org/articles/full_view/21"""

import re
import struct
from typing import Iterator, NamedTuple
from typing_extensions import Buffer
from reccmp.formats import PEImage

# Magic strings:
# - 0x19930520: up to VC6
# - 0x19930521: VC7.x(2002-2003)
# - 0x19930522: VC8 (2005)
FUNCINFO_MAGIC_RE = re.compile(rb"[\x20-\x22]\x05\x93\x19", flags=re.S)


# Match `mov eax, ____` instructions followed by jmp opcode. `B8 .... E9`
MOV_EAX_RE = re.compile(rb"(?=\xb8(.{4})\xe9)", flags=re.S)

# A function with a guarded buffer (/GS) gets a handler that checks the security cookie(s)
# before it loads the FuncInfo address:
#   mov edx, [esp + 8]
#   lea eax, [edx + <frame offset>]
#   mov ecx, [edx + <cookie offset>]
#   xor ecx, eax
#   call __security_check_cookie
#   (add eax, <n>; mov ecx, [edx + <cookie offset>]; xor ecx, eax; call ...)   second cookie, if any
#   mov eax, <FuncInfo>
#   jmp ___CxxFrameHandler
# The handler's address, the one the function pushes, is that of the first instruction.
_COOKIE_LOAD = rb"\x8b(?:\x4a.|\x8a.{4})\x33\xc8\xe8.{4}"
COOKIE_CHECK_RE = re.compile(
    rb"\x8b\x54\x24\x08\x8d(?:\x42.|\x82.{4})"
    + _COOKIE_LOAD
    + rb"(?:(?:\x83\xc0.|\x05.{4})"
    + _COOKIE_LOAD
    + rb")?\Z",
    flags=re.S,
)
# 4 + 6 + 13 + (5 + 13)
COOKIE_CHECK_MAX_SIZE = 41


def cookie_check_size(preceding: bytes) -> int:
    """Size of the security cookie check that ends the given bytes, the ones in front of
    a handler's `mov eax, <FuncInfo>`. Zero if they do not end with one."""
    match = COOKIE_CHECK_RE.search(preceding)
    return len(preceding) - match.start() if match else 0


class UnwindMapEntry(NamedTuple):
    target_state: int
    action_addr: int


class FuncInfo(NamedTuple):
    addr: int
    unwinds: tuple[UnwindMapEntry, ...]


def find_funcinfo_offsets_in_buffer(buf: Buffer) -> Iterator[int]:
    """Return offsets of the FuncInfo magic number."""
    for match in FUNCINFO_MAGIC_RE.finditer(buf):
        yield match.start()


def find_funcinfo_in_buffer(buf: Buffer, base_addr: int) -> Iterator[FuncInfo]:
    """Parse the FuncInfo struct and return its location."""
    for ofs in find_funcinfo_offsets_in_buffer(buf):
        # TODO: The structure may vary depending on the magic string.
        # We support format 19930520 to start.
        max_state, unwind_map_addr = struct.unpack_from("<4x2I", buf, offset=ofs)

        # Unwind offset is an absolute address.
        unwind_map_ofs = unwind_map_addr - base_addr
        unwinds = tuple(
            UnwindMapEntry(
                *struct.unpack_from("<iI", buf, offset=unwind_map_ofs + 8 * i)
            )
            for i in range(max_state)
        )

        yield FuncInfo(addr=base_addr + ofs, unwinds=unwinds)


def find_funcinfo(image: PEImage) -> Iterator[FuncInfo]:
    """Find all FuncInfo structs in the image."""
    for region in image.get_const_regions():
        yield from find_funcinfo_in_buffer(region.data, region.addr)


def find_mov_eax_jmp_in_buffer(
    buf: Buffer, base_addr: int = 0
) -> Iterator[tuple[int, bytes]]:
    """Return offsets in the buffer that match a `mov eax, ____` instruction followed by `jmp`."""
    for match in MOV_EAX_RE.finditer(buf):
        yield (base_addr + match.start(), match.group(1))


def find_eh_handlers(image: PEImage) -> Iterator[tuple[int, FuncInfo]]:
    """Find each SEH handler function and its associated FuncInfo struct."""

    # There can be multiple code and const data sections in a program.
    # I'm not sure how the pairing of those would work (or if we could recognize it)
    # so we begin by detecting all FuncInfo structs before searching for the handlers.
    all_funcinfo = list(find_funcinfo(image))

    # Convert the FuncInfo address back into the LE byte string so it's easier to match it.
    bytes_to_addr = {struct.pack("<I", f.addr): f for f in all_funcinfo}

    for region in image.get_code_regions():
        for handler_addr, funcinfo_bytes in find_mov_eax_jmp_in_buffer(
            region.data, region.addr
        ):
            # If the address in the MOV EAX is one of our FuncInfo addresses
            if (funcinfo := bytes_to_addr.get(funcinfo_bytes)) is not None:
                # The handler starts at the security cookie check, if it has one.
                ofs = handler_addr - region.addr
                handler_addr -= cookie_check_size(
                    bytes(region.data[max(0, ofs - COOKIE_CHECK_MAX_SIZE) : ofs])
                )
                # Return the EH handler address and the referenced FuncInfo struct
                yield (handler_addr, funcinfo)
