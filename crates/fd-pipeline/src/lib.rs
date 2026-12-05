//! The whole-program driver of fast-decomp: loads an image, discovers its functions, runs every
//! function through the per-function pipeline (lift, optimize, structure, text) bottom-up over
//! the call graph and in parallel, and delivers the results in address order.
//! See `docs/internals/PIPELINE.md`.

mod annotate;
mod classdecl;
mod classes;
mod classflow;
mod classtypes;
mod cnames;
mod context;
mod data;
mod debuginfo;
mod demand;
mod describe;
mod facts;
mod fixpoint;
pub mod hw;
mod invalidate;
mod json;
pub mod libsig;
mod names;
mod project;
mod rerun;
mod resident;
mod resolver;
mod run;
mod schedule;
mod session;
mod sink;
mod stats;
mod strnames;
mod structgroups;
mod sys;
mod text;
pub mod tree;
mod typedecl;
mod vcalls;
mod worker;

#[cfg(test)]
mod tests;

pub use annotate::{
    AnnotateInput, AnnotateResult, Annotated, DefsImported, TypesAdded, annotate, annotate_defs,
    annotate_types, input_line, normalized, read_project,
};
pub use classdecl::ClassLayoutStats;
pub use classes::{
    matching as matching_classes, write_class_list, write_class_page, write_classes, write_methods,
};
pub use classflow::{FlowStats, Untyped};
pub use data::{
    XrefQuery, quoted, target_name, write_files as write_data_files, write_globals_tsv, write_string_rows,
    write_strings, write_vtables, write_xref_report,
};
pub use describe::{decompile_json, write_decompile_fields};
pub use fixpoint::{FixpointStats, RecursionStats};
pub use json::{JsonWriter, escape as json_escape};
pub use names::{
    FuncName, FunctionName, ImportName, MAX_STRING_LEN, MIN_STRING_LEN, NameForms, NameSource, Names,
};
pub use project::{
    Bound, PlacedParam, PlacedSig, UserFunc, UserGlobal, abi_of, fingerprint, spell_sig, unanchored_records,
};
pub use resident::{OpenStats, Rendered, Resident, Update};
pub use run::RunOptions;
pub use schedule::{Pass, Schedule};
pub use session::{
    Error, FuncInfo, FuncOptions, Options, SelectError, Selector, Session, load_image, open, open_exact,
};
pub use sink::{
    DirSink, Entry, FileSink, GLOBALS_FILE, MemorySink, NullSink, PRELUDE_FILE, STRUCTS_FILE, Sink,
    TYPES_FILE, function_file, looks_like_export, with_header_lines,
};
pub use stats::{ClassCounts, DataCounts, FuncStats, RunStats, Section, Stage, State, StringCounts};
pub use strnames::{functions_from_source, source_of, write_reporters};
pub use structgroups::{GroupMember, GroupRole, StructGroups};
pub use sys::{peak_rss_bytes, process_cpu_nanos, release_free_memory, rss_now};
pub use text::image_info;
pub use vcalls::VcallCounts;
pub use worker::{FuncOutput, IrStage, Summary, TextOptions, VerifyOptions, Worker};

// What the command-line tool and analysis crates need from the lower crates.
pub use fd_classes;
pub use fd_core::{self, Diagnostic, Va, prof};
pub use fd_data;
pub use fd_discover::{self, FuncId};
pub use fd_image::{self, Arch, Compiler, Format, Image, SectionKind, SymbolKind, Toolchain};
pub use fd_ir;
pub use fd_libid;
pub use fd_names;
pub use fd_opt;
pub use fd_project;
