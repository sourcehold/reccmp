"""Converts x86 machine code into text (i.e. assembly). The end goal is to
compare the code in the original and recomp binaries, using longest common
subsequence (LCS), i.e. difflib.SequenceMatcher.
The capstone library takes the raw bytes and gives us the mnemonic
and operand(s) for each instruction. We need to "sanitize" the text further
so that virtual addresses are replaced by symbol name or a generic
placeholder string."""

import re
from collections.abc import Collection, Mapping
from enum import Enum
from functools import cache
from typing import NamedTuple, Protocol
from typing_extensions import Buffer
from .const import JUMP_MNEMONICS, SINGLE_OPERAND_INSTS
from .instgen import DisasmLiteTuple, InstructGen, SectionType
from .replacement import AddrTestProtocol, NameReplacementProtocol

AsmExcerpt = list[tuple[int | None, str]]

ptr_replace_regex = re.compile(r"(?<=\[)(0x[0-9a-f]+)(?=\])")

displace_replace_regex = re.compile(r"(?<= )(0x[0-9a-f]+)(?=\])")

# For matching an immediate value operand
immediate_replace_regex = re.compile(r"(?<=, )(0x[0-9a-f]+)")

# Any number, to reduce an instruction to its shape
hex_regex = re.compile(r"0x[0-9a-f]+")

# Size in bytes of a near JMP with a 32-bit relative displacement (opcode 0xE9).
# A tail call uses this encoding; a jump inside the function usually fits in the
# 2-byte short form.
TAIL_CALL_JMP_SIZE = 5


class FixupLookupProtocol(Protocol):
    def __call__(self, addr: int, size: int, /) -> Collection[int]:
        """The values that the image's relocation table patches inside the
        `size` bytes of code at `addr`: the addresses that instruction holds."""


class OperandKind(Enum):
    MEMORY = "mem"
    """An absolute memory operand, `[0x1234]`. Always an address."""
    DISPLACEMENT = "disp"
    """The displacement of a memory operand with a register, `[eax + 0x1234]`."""
    IMMEDIATE = "imm"
    """A bare number: `push 0x1234` or `mov eax, 0x1234`."""


class Operand(NamedTuple):
    """One number in an instruction and what we printed for it."""

    value: int
    text: str
    kind: OperandKind
    numbered: bool
    """True if the operand used up a placeholder number, whether or not it
    printed a placeholder. See `ParseAsm._next_placeholder`."""


@cache
def from_hex(string: str) -> int | None:
    try:
        return int(string, 16)
    except ValueError:
        pass

    return None


class ParseAsm:
    # pylint: disable=too-many-instance-attributes
    def __init__(
        self,
        addr_test: AddrTestProtocol | None = None,
        name_lookup: NameReplacementProtocol | None = None,
        is_32bit: bool = True,
        fixups: FixupLookupProtocol | None = None,
    ) -> None:
        self.addr_test = addr_test
        self.name_lookup = name_lookup
        self.is_32bit = is_32bit
        # Only for an image with a relocation table: the values in an
        # instruction that the loader patches. Those, and only those, are
        # addresses.
        self.fixups = fixups

        self.replacements: dict[int, str] = {}
        self.indirect_replacements: dict[int, str] = {}
        # Target address of each direct CALL in the function, mapped to the
        # operand text used for it. Consumers use this to detect calls that
        # are routed through a wrapper function in the other binary.
        self.call_targets: dict[int, str] = {}
        # Target address of each 5-byte near JMP in the function, mapped to the
        # operand text used for it. These are the tail calls: a JMP to another
        # function in place of a CALL followed by a RET.
        self.jump_targets: dict[int, str] = {}
        # For each line of the last parse: the instruction with every number
        # masked out, and the numbers in it that could be an address. Lining
        # up the lines of the two binaries by their skeletons pairs each
        # number with the one in the same place on the other side, which is
        # what tells an address from a constant. See `pairing.py`.
        self.skeletons: list[str] = []
        self.operands: list[tuple[Operand, ...]] = []
        self._line_operands: list[Operand] = []
        # Every value that has used up a placeholder number so far, keyed as
        # ("d", addr) for a direct and ("i", addr) for an indirect reference.
        self._numbered: set[tuple[str, int]] = set()
        # The addresses in the current instruction according to the
        # relocation table, or None if the image has no relocation table.
        self._inst_fixups: Collection[int] | None = None
        # What the comparison with the other binary decided about particular
        # values. Each applies to the one parse it was given to.
        self.constant_veto: frozenset[int] = frozenset()
        self.label_override: Mapping[int, str] = {}
        self.reserve_number: frozenset[int] = frozenset()
        self.number_placeholders = True

    def reset(self):
        self.replacements = {}
        self.indirect_replacements = {}
        self.call_targets = {}
        self.jump_targets = {}
        self.skeletons = []
        self.operands = []
        self._line_operands = []
        self._numbered = set()
        self._inst_fixups = None

    def replacement_names(self) -> set[str]:
        """Every name or placeholder substituted into the asm of the last parse."""
        return set(self.replacements.values()) | set(
            self.indirect_replacements.values()
        )

    def is_addr(self, value: int) -> bool:
        """Is this number in the current instruction an address?

        A relocation table settles it: the loader patches every address in the
        code, so a value is an address if and only if a fixup in this
        instruction carries it. Whether it merely falls inside the image, or
        inside something we know about, is then beside the point.

        Without one we fall back to the user-provided address test, which can
        only ask whether we know of something at that address. The comparison
        with the other binary makes up for that weaker evidence afterwards."""
        if self._inst_fixups is not None:
            return value in self._inst_fixups

        if callable(self.addr_test):
            return self.addr_test(value)

        return False

    def lookup(
        self, addr: int, exact: bool = False, indirect: bool = False
    ) -> str | None:
        """Wrapper for user-provided name lookup"""
        if callable(self.name_lookup):
            return self.name_lookup(addr, exact=exact, indirect=indirect)

        return None

    def _next_placeholder(self) -> str:
        """The placeholder number corresponds to the number of addresses we have
        already replaced. This is so the number will be consistent across the diff
        if we can replace some symbols with actual names in recomp but not orig.

        A value in `reserve_number` uses up a number although we print it as a
        number: the other binary took the value in its place for an address,
        and if only that side counted it, every later placeholder would be
        numbered one higher there and differ for no reason."""
        number = len(self._numbered) + 1
        return f"<OFFSET{number}>" if self.number_placeholders else "<OFFSET>"

    def replace(self, addr: int, exact: bool = False) -> str:
        """Provide a replacement name for the given address."""
        if addr in self.replacements:
            return self.replacements[addr]

        name = self.label_override.get(addr)
        if name is None:
            name = self.lookup(addr, exact=exact)
        if name is None:
            name = self._next_placeholder()

        self._numbered.add(("d", addr))
        self.replacements[addr] = name
        return name

    def keep_number(self, value: int) -> str:
        """The text for a value we have decided is not an address."""
        if value in self.reserve_number:
            self._numbered.add(("d", value))

        return hex(value)

    def indirect_replace(self, addr: int) -> str:
        if addr in self.indirect_replacements:
            return self.indirect_replacements[addr]

        name = self.lookup(addr, exact=True, indirect=True)
        if name is None:
            name = self._next_placeholder()

        self._numbered.add(("i", addr))
        self.indirect_replacements[addr] = name
        return name

    def _log(self, value: int, text: str, kind: OperandKind):
        self._line_operands.append(
            Operand(value, text, kind, ("d", value) in self._numbered)
        )

    def hex_replace_always(self, match: re.Match) -> str:
        """If a pointer value was matched, always insert a placeholder"""
        value = int(match.group(1), 16)
        text = self.replace(value)
        self._log(value, text, OperandKind.MEMORY)
        return text

    def ambiguous_operand(self, value: int, kind: OperandKind) -> str:
        """For a number that may be an address or a constant: an immediate,
        or the displacement of a memory operand with a register. We only want
        to use the placeholder if we are sure that this is an address."""
        if value in self.constant_veto:
            text = self.keep_number(value)
        elif value in self.label_override or self.is_addr(value):
            text = self.replace(value)
        else:
            text = self.keep_number(value)

        self._log(value, text, kind)
        return text

    def hex_replace_relocated(self, match: re.Match) -> str:
        """For replacing immediate value operands."""
        return self.ambiguous_operand(int(match.group(1), 16), OperandKind.IMMEDIATE)

    def hex_replace_displacement(self, match: re.Match) -> str:
        """For the displacement in `ptr [register + something]`. We only
        want addresses here, otherwise we would use a placeholder for every
        stack variable, vtable call, or this->member access."""
        return self.ambiguous_operand(int(match.group(1), 16), OperandKind.DISPLACEMENT)

    def hex_replace_annotated(self, match: re.Match) -> str:
        """For replacing immediate value operands. Here we replace the value
        only if the name lookup returns something. Do not use a placeholder."""
        value = int(match.group(1), 16)
        if value in self.constant_veto:
            text = self.keep_number(value)
        elif value in self.label_override:
            text = self.replace(value)
        elif (self._inst_fixups is None or value in self._inst_fixups) and (
            name := self.lookup(value)
        ) is not None:
            text = name
        else:
            text = self.keep_number(value)

        self._log(value, text, OperandKind.IMMEDIATE)
        return text

    def hex_replace_indirect(self, match: re.Match) -> str:
        """Edge case for hex_replace_always. The context of the instruction
        tells us that the pointer value is an absolute indirect.
        So we go to that location in the binary to get the address.
        If we cannot identify the indirect address, fall back to a lookup
        on the original pointer value so we might display something useful."""
        value = int(match.group(1), 16)
        return self.indirect_replace(value)

    def sanitize(self, inst: DisasmLiteTuple) -> tuple[str, str]:
        # For jumps or calls, if the entire op_str is a hex number, the value
        # is a relative offset.
        # Otherwise (i.e. it looks like `dword ptr [address]`) it is an
        # absolute indirect that we will handle below.
        # Providing the starting address of the function to capstone.disasm has
        # automatically resolved relative offsets to an absolute address.
        # We will have to undo this for some of the jumps or they will not match.
        inst_address, inst_size, inst_mnemonic, inst_op_str = inst
        self._line_operands = []
        self._inst_fixups = (
            self.fixups(inst_address, inst_size) if self.fixups is not None else None
        )

        if (
            inst_mnemonic in SINGLE_OPERAND_INSTS
            and (op_str_address := from_hex(inst_op_str)) is not None
        ):
            if inst_mnemonic == "call":
                replacement = self.replace(op_str_address, exact=True)
                self.call_targets[op_str_address] = replacement
                return (inst_mnemonic, replacement)

            if inst_mnemonic == "push":
                # To avoid falling into jump handling
                return (
                    inst_mnemonic,
                    self.ambiguous_operand(op_str_address, OperandKind.IMMEDIATE),
                )

            if inst_mnemonic == "jmp":
                # The unwind section contains JMPs to other functions.
                # If we have a name for this address, use it. If not,
                # do not create a new placeholder. We will instead
                # fall through to generic jump handling below.
                potential_name = self.lookup(op_str_address, exact=True)
                if potential_name is not None:
                    if inst_size == TAIL_CALL_JMP_SIZE:
                        self.jump_targets[op_str_address] = potential_name
                    return (inst_mnemonic, potential_name)

            # Else: this is any jump
            # Show the jump offset rather than the absolute address
            jump_displacement = op_str_address - (inst_address + inst_size)
            replacement = hex(jump_displacement)
            if inst_mnemonic == "jmp" and inst_size == TAIL_CALL_JMP_SIZE:
                # A tail call to a function we have no name for. Record it
                # anyway: the other binary may reach the same function via a
                # wrapper whose name embeds this address.
                self.jump_targets[op_str_address] = replacement
            return (inst_mnemonic, replacement)

        if inst_mnemonic == "call":
            # Special handling for absolute indirect CALL.
            op_str = ptr_replace_regex.sub(self.hex_replace_indirect, inst_op_str)
        else:
            op_str = ptr_replace_regex.sub(self.hex_replace_always, inst_op_str)

            # We only want relocated addresses for pointer displacement.
            # i.e. ptr [register + something]
            # Otherwise we would use a placeholder for every stack variable,
            # vtable call, or this->member access.
            op_str = displace_replace_regex.sub(self.hex_replace_displacement, op_str)

        # In the event of pointer comparison, only replace the immediate value
        # if it is a known address.
        if inst_mnemonic == "cmp":
            op_str = immediate_replace_regex.sub(self.hex_replace_annotated, op_str)
        else:
            op_str = immediate_replace_regex.sub(self.hex_replace_relocated, op_str)

        return (inst_mnemonic, op_str)

    def _add_line(
        self,
        asm: AsmExcerpt,
        addr: int | None,
        text: str,
        skeleton: str,
        operands: tuple[Operand, ...] = (),
    ):
        asm.append((addr, text))
        self.skeletons.append(skeleton)
        self.operands.append(operands)

    def parse_asm(
        self,
        data: Buffer,
        start_addr: int,
        constant_veto: Collection[int] = (),
        label_override: Mapping[int, str] | None = None,
        reserve_number: Collection[int] = (),
    ) -> AsmExcerpt:
        """Disassemble and sanitize the function.

        The optional parameters carry what the comparison with the other
        binary decided about particular values (see `pairing.py`):
        * constant_veto:  print these as numbers, not as addresses.
        * label_override: print these with the given label.
        * reserve_number: print these as numbers, but count them towards the
                          placeholder numbering as if they had been replaced."""
        self.reset()
        self.constant_veto = frozenset(constant_veto)
        self.label_override = label_override or {}
        self.reserve_number = frozenset(reserve_number)
        asm: AsmExcerpt = []

        ig = InstructGen(bytes(data), start_addr, self.is_32bit)

        for section in ig.sections:
            if section.type == SectionType.CODE:
                for inst in section.contents:
                    inst_address, inst_size, inst_mnemonic, inst_op_str = inst
                    # If there is no pointer or immediate value in the op_str,
                    # there is nothing to sanitize.
                    # This leaves us with cases where a small immediate value or
                    # small displacement (this.member or vtable calls) appears.
                    # If we assume that instructions we want to sanitize need to be 5
                    # bytes -- 1 for the opcode and 4 for the address -- exclude cases
                    # where the hex value could not be an address.
                    # The exception is jumps which are as small as 2 bytes
                    # but are still useful to sanitize.
                    if "0x" in inst_op_str and (
                        inst_mnemonic in JUMP_MNEMONICS
                        or inst_size > 4
                        or not self.is_32bit
                    ):
                        result = self.sanitize(inst)
                        operands = tuple(self._line_operands)
                    else:
                        result = (inst_mnemonic, inst_op_str)
                        operands = ()

                    # mnemonic + " " + op_str
                    self._add_line(
                        asm,
                        inst_address,
                        " ".join(result),
                        f"{inst_mnemonic} {hex_regex.sub('#', inst_op_str)}",
                        operands,
                    )
            elif section.type == SectionType.ADDR_TAB:
                self._add_line(asm, None, "Jump table:", "Jump table:")
                for ofs, target in section.contents:
                    # Jumps in jump tables are absolute, which can lead to false positives
                    # when the function does not have the same address in orig and recomp.
                    # Therefore, we compute where the jump will go relative to the start of the function.
                    target_relative_to_function_start = target - start_addr
                    text = f"start + 0x{(target_relative_to_function_start):x}"
                    self._add_line(asm, ofs, text, text)

            elif section.type == SectionType.DATA_TAB:
                self._add_line(asm, None, "Data table:", "Data table:")
                for ofs, b in section.contents:
                    self._add_line(asm, ofs, hex(b), hex(b))

        return asm
