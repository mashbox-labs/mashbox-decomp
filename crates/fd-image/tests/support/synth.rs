//! Synthetic images for cases no available toolchain produces: delay imports, forwarders, chained
//! unwind info, Control Flow Guard tables, COFF symbols with long names, Mach-O chained fixups,
//! and deliberately odd layouts.

/// A growable little-endian byte buffer.
#[derive(Default, Clone)]
pub struct Bytes(pub Vec<u8>);

impl Bytes {
    pub fn new() -> Bytes {
        Bytes(Vec::new())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn u8(&mut self, v: u8) -> &mut Bytes {
        self.0.push(v);
        self
    }

    pub fn u16(&mut self, v: u16) -> &mut Bytes {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn u32(&mut self, v: u32) -> &mut Bytes {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn u64(&mut self, v: u64) -> &mut Bytes {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn bytes(&mut self, v: &[u8]) -> &mut Bytes {
        self.0.extend_from_slice(v);
        self
    }

    /// A NUL-terminated string.
    pub fn cstr(&mut self, s: &str) -> &mut Bytes {
        self.0.extend_from_slice(s.as_bytes());
        self.0.push(0);
        self
    }

    /// A name in a fixed-width, NUL-padded field.
    pub fn fixed(&mut self, s: &str, width: usize) -> &mut Bytes {
        assert!(s.len() <= width);
        self.0.extend_from_slice(s.as_bytes());
        self.0.resize(self.0.len() + width - s.len(), 0);
        self
    }

    pub fn pad_to(&mut self, len: usize) -> &mut Bytes {
        assert!(self.0.len() <= len, "content of {} bytes does not fit in {len}", self.0.len());
        self.0.resize(len, 0);
        self
    }

    pub fn align(&mut self, to: usize) -> &mut Bytes {
        let len = self.0.len().next_multiple_of(to);
        self.pad_to(len)
    }

    /// Overwrites bytes at `at`, growing the buffer if needed.
    pub fn put(&mut self, at: usize, v: &[u8]) -> &mut Bytes {
        if self.0.len() < at + v.len() {
            self.0.resize(at + v.len(), 0);
        }
        self.0[at..at + v.len()].copy_from_slice(v);
        self
    }

    pub fn put_u32(&mut self, at: usize, v: u32) -> &mut Bytes {
        self.put(at, &v.to_le_bytes())
    }

    pub fn put_u64(&mut self, at: usize, v: u64) -> &mut Bytes {
        self.put(at, &v.to_le_bytes())
    }
}

pub fn uleb(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

// ---- PE ----------------------------------------------------------------------------------------

pub const PE_BASE: u64 = 0x1_4000_0000;
pub const SCN_CODE: u32 = 0x6000_0020; // CNT_CODE | MEM_EXECUTE | MEM_READ
pub const SCN_RDATA: u32 = 0x4000_0040; // CNT_INITIALIZED_DATA | MEM_READ
pub const SCN_DATA: u32 = 0xc000_0040; // ... | MEM_WRITE
pub const SCN_BSS: u32 = 0xc000_0080; // CNT_UNINITIALIZED_DATA | MEM_READ | MEM_WRITE

#[derive(Clone)]
pub struct PeSection {
    pub name: String,
    pub rva: u32,
    pub virtual_size: u32,
    pub flags: u32,
    pub data: Vec<u8>,
    /// `SizeOfRawData` when it should differ from the data length.
    pub raw_size: Option<u32>,
    /// `PointerToRawData` when it should differ from where the data is written.
    pub raw_ptr: Option<u32>,
}

impl PeSection {
    pub fn new(name: &str, rva: u32, flags: u32, data: Vec<u8>) -> PeSection {
        PeSection {
            name: name.to_string(),
            rva,
            virtual_size: data.len() as u32,
            flags,
            data,
            raw_size: None,
            raw_ptr: None,
        }
    }
}

/// A PE32+ file assembled from explicit parts. Section data is laid out in the file in the order
/// given, each at the next multiple of 0x200 after the headers.
#[derive(Clone)]
pub struct Pe {
    pub machine: u16,
    pub optional_magic: u16,
    pub entry_rva: u32,
    pub subsystem: u16,
    pub section_alignment: u32,
    pub size_of_headers: u32,
    pub sections: Vec<PeSection>,
    pub dirs: [(u32, u32); 16],
    /// Raw COFF symbol records (18 bytes each) and the string table that follows them.
    pub coff_symbols: Vec<u8>,
    pub coff_strings: Vec<u8>,
}

impl Default for Pe {
    fn default() -> Pe {
        Pe {
            machine: 0x8664,
            optional_magic: 0x20b,
            entry_rva: 0,
            subsystem: 3,
            section_alignment: 0x1000,
            size_of_headers: 0x400,
            sections: Vec::new(),
            dirs: [(0, 0); 16],
            coff_symbols: Vec::new(),
            coff_strings: Vec::new(),
        }
    }
}

impl Pe {
    pub fn new(sections: Vec<PeSection>) -> Pe {
        Pe { sections, ..Pe::default() }
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = Bytes::new();
        out.bytes(b"MZ").pad_to(0x3c).u32(0x40);
        out.bytes(b"PE\0\0");
        // File offsets of the section data, and of the COFF symbols after it.
        let mut offsets = Vec::new();
        let mut cursor = 0x400usize;
        for section in &self.sections {
            offsets.push(cursor);
            cursor = (cursor + section.data.len()).next_multiple_of(0x200);
        }
        let symbols_at = if self.coff_symbols.is_empty() { 0 } else { cursor };
        // COFF header.
        out.u16(self.machine).u16(self.sections.len() as u16).u32(0);
        out.u32(symbols_at as u32).u32((self.coff_symbols.len() / 18) as u32);
        out.u16(240).u16(0x22);
        // Optional header (PE32+): 112 bytes of fields, then 16 data directories.
        let optional = out.len();
        out.u16(self.optional_magic).pad_to(optional + 16);
        out.u32(self.entry_rva).u32(0x1000);
        out.u64(PE_BASE).u32(self.section_alignment).u32(0x200);
        out.pad_to(optional + 56);
        let image_size = self.sections.iter().map(|s| s.rva + s.virtual_size).max().unwrap_or(0x1000);
        out.u32(image_size.next_multiple_of(0x1000)).u32(self.size_of_headers);
        out.pad_to(optional + 68).u16(self.subsystem);
        out.pad_to(optional + 108).u32(16);
        for (rva, size) in self.dirs {
            out.u32(rva).u32(size);
        }
        assert_eq!(out.len(), optional + 240);
        for (section, &offset) in self.sections.iter().zip(&offsets) {
            out.fixed(&section.name, 8);
            out.u32(section.virtual_size).u32(section.rva);
            out.u32(section.raw_size.unwrap_or(section.data.len() as u32));
            let pointer =
                if section.data.is_empty() && section.raw_ptr.is_none() { 0 } else { offset as u32 };
            out.u32(section.raw_ptr.unwrap_or(pointer));
            out.pad_to(out.len() + 12).u32(section.flags);
        }
        assert!(out.len() <= 0x400, "too many sections for the header area");
        for (section, &offset) in self.sections.iter().zip(&offsets) {
            out.pad_to(offset).bytes(&section.data);
        }
        if !self.coff_symbols.is_empty() {
            out.pad_to(symbols_at).bytes(&self.coff_symbols);
            out.u32(self.coff_strings.len() as u32 + 4).bytes(&self.coff_strings);
        }
        out.0
    }
}

/// One COFF symbol record. A `name` longer than 8 bytes must be given as a string-table offset.
pub fn coff_symbol(
    name: Result<&str, u32>,
    value: u32,
    section: i16,
    kind: u16,
    class: u8,
    aux: u8,
) -> Vec<u8> {
    let mut rec = Bytes::new();
    match name {
        Ok(short) => rec.fixed(short, 8),
        Err(offset) => rec.u32(0).u32(offset),
    };
    rec.u32(value).u16(section as u16).u16(kind).u8(class).u8(aux);
    rec.0
}

// ---- Mach-O ------------------------------------------------------------------------------------

pub const MACHO_BASE: u64 = 0x1_0000_0000;
pub const CPU_ARM64: u32 = 0x0100_000c;
pub const CPU_X86_64: u32 = 0x0100_0007;

pub struct MachoSection {
    pub name: &'static str,
    pub addr: u64,
    pub size: u64,
    pub offset: u32,
    pub flags: u32,
    pub reserved1: u32,
    pub reserved2: u32,
}

/// A Mach-O 64 file assembled from load commands and file contents placed at explicit offsets.
pub struct Macho {
    pub cpu: u32,
    pub filetype: u32,
    pub commands: Vec<Vec<u8>>,
    pub contents: Vec<(usize, Vec<u8>)>,
    pub size: usize,
}

impl Macho {
    pub fn new(size: usize) -> Macho {
        Macho { cpu: CPU_ARM64, filetype: 2, commands: Vec::new(), contents: Vec::new(), size }
    }

    pub fn command(&mut self, cmd: u32, body: &[u8]) -> &mut Macho {
        let mut c = Bytes::new();
        c.u32(cmd).u32(0).bytes(body).align(8);
        let size = c.len() as u32;
        c.put_u32(4, size);
        self.commands.push(c.0);
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn segment(
        &mut self,
        name: &str,
        vmaddr: u64,
        vmsize: u64,
        fileoff: u64,
        filesize: u64,
        prot: u32,
        flags: u32,
        sections: &[MachoSection],
    ) -> &mut Macho {
        let mut body = Bytes::new();
        body.fixed(name, 16).u64(vmaddr).u64(vmsize).u64(fileoff).u64(filesize);
        body.u32(prot).u32(prot).u32(sections.len() as u32).u32(flags);
        for s in sections {
            body.fixed(s.name, 16).fixed(name, 16).u64(s.addr).u64(s.size).u32(s.offset);
            body.u32(0).u32(0).u32(0).u32(s.flags).u32(s.reserved1).u32(s.reserved2).u32(0);
        }
        self.command(0x19, &body.0)
    }

    /// A `linkedit_data_command` (function starts, data in code, chained fixups, exports trie).
    pub fn linkedit(&mut self, cmd: u32, offset: usize, data: Vec<u8>) -> &mut Macho {
        let mut body = Bytes::new();
        body.u32(offset as u32).u32(data.len() as u32);
        self.contents.push((offset, data));
        self.command(cmd, &body.0)
    }

    pub fn dylib(&mut self, name: &str) -> &mut Macho {
        let mut body = Bytes::new();
        body.u32(24).u32(0).u32(0).u32(0).cstr(name);
        self.command(0xc, &body.0)
    }

    pub fn content(&mut self, offset: usize, data: Vec<u8>) -> &mut Macho {
        self.contents.push((offset, data));
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = Bytes::new();
        let commands_size: usize = self.commands.iter().map(Vec::len).sum();
        out.u32(0xfeed_facf).u32(self.cpu).u32(0).u32(self.filetype);
        out.u32(self.commands.len() as u32).u32(commands_size as u32).u32(0).u32(0);
        for command in &self.commands {
            out.bytes(command);
        }
        out.pad_to(self.size);
        for (offset, data) in &self.contents {
            assert!(offset + data.len() <= self.size, "content at {offset:#x} leaves the file");
            out.put(*offset, data);
        }
        out.0
    }
}

/// Wraps Mach-O slices in a fat header: `(cpu type, bytes)` per slice, each aligned to 0x4000.
pub fn fat(slices: &[(u32, &[u8])], wide: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(if wide { 0xcafe_babfu32 } else { 0xcafe_babe }).to_be_bytes());
    out.extend_from_slice(&(slices.len() as u32).to_be_bytes());
    let mut offset = 0x4000usize;
    let mut placed = Vec::new();
    for (cpu, bytes) in slices {
        out.extend_from_slice(&cpu.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        if wide {
            out.extend_from_slice(&(offset as u64).to_be_bytes());
            out.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
            out.extend_from_slice(&14u32.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
        } else {
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(&14u32.to_be_bytes());
        }
        placed.push((offset, *bytes));
        offset = (offset + bytes.len()).next_multiple_of(0x4000);
    }
    for (offset, bytes) in placed {
        out.resize(offset, 0);
        out.extend_from_slice(bytes);
    }
    out
}
