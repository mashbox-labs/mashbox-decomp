//! Hand-written functions and the exact text they emit. Every case also passes the AST-vs-IR
//! trace check (`support::emit` runs it).

mod support;

use fd_core::Va;
use fd_emit::{
    AddressKind, CallFact, EmitOptions, EnumFact, Facts, FieldFact, Names, ParamFact, ParamLoc, ResultFact,
    StructFact, TypeHint, ValueFact,
};
use fd_ir::Inst;
use fd_ir::test_isa::{R0, R1, R2, R3, R4};

#[track_caller]
fn check(ir: &str, expected: &str) {
    let text = support::emit(ir);
    assert_eq!(text, expected, "\n--- got:\n{text}");
}

/// A loop counter and an accumulator: each block parameter shares the variable of its arguments, the step is a `for` clause.
#[test]
fn counter_loop_sums_into_one_variable_each() {
    check(
        r#"func @0x1100 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 0
  jump b1(v1, v1)
b1(v2:64, v3:64):
  v4:1 = ult v2, v0
  branch v4, b2, b3
b2:
  v5:64 = add v3, v2
  v6:64 = const 1
  v7:64 = add v2, v6
  jump b1(v7, v5)
b3:
  return [r0=v3]
}"#,
        r#"// 0x1100 sub_1100
uint64_t sub_1100(uint64_t r1)
{
    uint64_t v1, v2;

    v1 = 0;
    for (v2 = 0; v1 < r1; v2 = v2 + v1, v1 = v1 + 1) {
    }
    return /*r0*/ v2;
}
"#,
    );
}

/// Two parameters swapped on the back edge: a cycle of copies, broken with one temporary.
#[test]
fn rotating_parameters_need_a_temporary() {
    check(
        r#"func @0x1200 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = const 0
  jump b1(v0, v1, v2)
b1(v3:64, v4:64, v5:64):
  v6:64 = const 5
  v7:1 = ult v5, v6
  branch v7, b2, b3
b2:
  v8:64 = const 1
  v9:64 = add v5, v8
  jump b1(v4, v3, v9)
b3:
  v10:64 = sub v3, v4
  return [r0=v10]
}"#,
        r#"// 0x1200 sub_1200
uint64_t sub_1200(uint64_t r1, uint64_t r2)
{
    uint64_t v1, v2;

    for (v1 = 0; v1 < 5; v1 = v1 + 1, v2 = r2, r2 = r1, r1 = v2) {
    }
    return /*r0*/ r1 - r2;
}
"#,
    );
}

/// Nested conditions print as an `else if` chain; a value used only signed is compared through a signed cast.
#[test]
fn else_if_chain() {
    check(
        r#"func @0x1300 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:32 = trunc v0
  v2:32 = const 10
  v3:1 = slt v1, v2
  branch v3, b1, b2
b1:
  v4:32 = const 1
  jump b5(v4)
b2:
  v5:32 = const 20
  v6:1 = slt v1, v5
  branch v6, b3, b4
b3:
  v7:32 = const 2
  jump b5(v7)
b4:
  v8:32 = const 3
  jump b5(v8)
b5(v9:32):
  v10:64 = zext v9
  return [r0=v10]
}"#,
        r#"// 0x1300 sub_1300
uint64_t sub_1300(uint64_t r1)
{
    uint32_t v1;

    if ((int32_t)r1 < 10) {
        v1 = 1;
    } else if ((int32_t)r1 < 20) {
        v1 = 2;
    } else {
        v1 = 3;
    }
    return /*r0*/ v1;
}
"#,
    );
}

/// Cases with one target share a label line; values print in the selector's signedness.
#[test]
fn switch_groups_cases_sorted_by_value() {
    check(
        r#"func @0x1400 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:32 = trunc v0
  switch v1, 1 => b1, 2 => b1, 4 => b2, 0xffffffff => b3, default => b4
b1:
  v2:64 = const 10
  jump b5(v2)
b2:
  v3:64 = const 20
  jump b5(v3)
b3:
  v4:64 = const 30
  jump b5(v4)
b4:
  v5:64 = const 0
  jump b5(v5)
b5(v6:64):
  return [r0=v6]
}"#,
        r#"// 0x1400 sub_1400
uint64_t sub_1400(uint64_t r1)
{
    uint64_t v1;

    switch ((uint32_t)r1) {
    case 1: case 2:
        v1 = 10;
        break;
    case 4:
        v1 = 20;
        break;
    case 0xffffffff:
        v1 = 30;
        break;
    default:
        v1 = 0;
        break;
    }
    return /*r0*/ v1;
}
"#,
    );
}

/// An operand block with a load is part of the condition, evaluated only when the first test passes.
#[test]
fn short_circuit_condition_with_a_load() {
    check(
        r#"func @0x1500 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 0
  v2:1 = ne v0, v1
  branch v2, b1, b3
b1:
  v3:32 = load v0
  v4:32 = const 7
  v5:1 = eq v3, v4
  branch v5, b2, b3
b2:
  v6:64 = const 1
  return [r0=v6]
b3:
  v7:64 = const 0
  return [r0=v7]
}"#,
        r#"// 0x1500 sub_1500
uint64_t sub_1500(uint64_t r1)
{
    if (r1 != 0 && *(uint32_u *)r1 == 7) {
        return /*r0*/ 1;
    }
    return /*r0*/ 0;
}
"#,
    );
}

/// A load before a store to the same address keeps a variable; the one after the store is inlined.
#[test]
fn loads_and_stores_keep_their_order() {
    check(
        r#"func @0x1600 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = load v0
  v3:64 = const 5
  store v0, v3
  v4:64 = load v1
  v5:64 = add v2, v4
  store v1, v5
  return [r0=v5]
}"#,
        r#"// 0x1600 sub_1600
uint64_t sub_1600(uint64_t r1, uint64_t r2)
{
    uint64_t v1, v2;

    v1 = *(uint64_u *)r1;
    *(uint64_u *)r1 = 5;
    v2 = v1 + *(uint64_u *)r2;
    *(uint64_u *)r2 = v2;
    return /*r0*/ v2;
}
"#,
    );
}

/// A call result used once moves into its user; two calls never share an expression when C would leave their order open.
#[test]
fn calls_inline_into_the_next_statement_only() {
    check(
        r#"func @0x1700 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v9:64 = entryreg sp
  v1:64 = const 0x401000
  v2 = call v1 direct=0x401000 [r1=v0, sp=v9] -> {r0}
  v3:64 = calldef v2, r0
  v4:64 = const 0x402000
  v5 = call v4 direct=0x402000 [r1=v3, sp=v9] -> {r0}
  v6:64 = calldef v5, r0
  v7 = call v4 direct=0x402000 [r1=v0, sp=v9] -> {r0}
  v8:64 = calldef v7, r0
  v10:64 = add v6, v8
  v11:64 = const 8
  v12:64 = add v9, v11
  return [r0=v10, sp=v12]
}"#,
        r#"// 0x1700 sub_1700
uint64_t sub_1700(uint64_t r1)
{
    uint64_t v1;

    v1 = sub_402000(/*r1*/ sub_401000(/*r1*/ r1));
    return /*r0*/ v1 + sub_402000(/*r1*/ r1);
}
"#,
    );
}

/// Frame accesses print as named locals; an address passed to a call as `&local`; above the entry stack pointer, the caller's frame.
#[test]
fn stack_locals_and_incoming_arguments() {
    check(
        r#"func @0x1800 isa=test form=ssa {
b0:
  v0:64 = entryreg sp
  v1:64 = entryreg r1
  v2:64 = const 0xfffffffffffffff0
  v3:64 = add v0, v2
  store v3, v1
  v4:64 = const 0xfffffffffffffff8
  v5:64 = add v0, v4
  v6:32 = trunc v1
  store v5, v6
  v7:64 = const 0x401000
  v8 = call v7 direct=0x401000 [r1=v3, sp=v3] -> {r0}
  v9:64 = load v3
  v10:32 = load v5
  v11:64 = zext v10
  v12:64 = add v9, v11
  v13:64 = const 16
  v14:64 = add v0, v13
  v15:64 = load v14
  v16:64 = add v12, v15
  v17:64 = const 8
  v18:64 = add v0, v17
  return [r0=v16, sp=v18]
}"#,
        r#"// 0x1800 sub_1800
uint64_t sub_1800(uint64_t r1)
{
    uint64_t local_10;
    uint32_t local_8;
    uint64_t stack_arg_1; // in the caller's frame: entry sp + 16

    local_10 = r1;
    local_8 = r1;
    sub_401000(/*r1*/ &local_10);
    return /*r0*/ local_10 + local_8 + stack_arg_1;
}
"#,
    );
}

/// `slt`, `ashr`, `sdiv` and `sext` print with the casts that give them their IR meaning; 8-bit arithmetic is cut back to 8 bits.
#[test]
fn signed_operations_cast_exactly() {
    check(
        r#"func @0x1900 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:32 = trunc v0
  v2:32 = const 3
  v3:1 = slt v1, v2
  v4:1 = ult v1, v2
  v5:1 = and v3, v4
  v6:32 = ashr v1, v2
  v7:32 = sdiv v1, v2
  v8:8 = trunc v0
  v9:8 = const 200
  v10:8 = add v8, v9
  v11:8 = const 4
  v12:8 = lshr v10, v11
  v13:16 = sext v12
  v14:64 = sext v13
  v15:64 = zext v5
  v16:64 = sext v6
  v17:64 = sext v7
  v18:64 = add v14, v15
  v19:64 = add v18, v16
  v20:64 = add v19, v17
  return [r0=v20]
}"#,
        r#"// 0x1900 sub_1900
uint64_t sub_1900(uint64_t r1)
{
    return /*r0*/ (int16_t)(int8_t)((uint8_t)((uint8_t)r1 - 56) >> 4) + (uint64_t)(((int32_t)r1 < 3) & ((uint32_t)r1 < 3)) + ((int32_t)r1 >> 3) + (int32_t)r1 / 3;
}
"#,
    );
}

/// Every non-proven thing is visible: traps, an unresolved jump to an undefined target, an unknown effect with its outputs, a call that does not return.
#[test]
fn traps_unknown_effects_and_undefs() {
    check(
        r#"func @0x1a00 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 0
  v2:1 = eq v0, v1
  branch v2, b1, b2
b1:
  trap.ud
b2:
  v3:64 = const 1
  v4:1 = eq v0, v3
  branch v4, b3, b4
b3:
  v5:64 = undef.value
  ijump v5 [r1=v0]
b4:
  v6 = unknown unlifted mem=rw [r1=v0] -> {r2}
  v7:64 = effectdef v6, r2
  v8:64 = udiv v7, v0
  trapif.of v4
  v9:64 = const 0x401000
  v10 = call v9 direct=0x401000 noreturn [r1=v8] -> {r0}
  unreachable
}"#,
        r#"// 0x1a00 sub_1a00
void sub_1a00(uint64_t r1)
{
    bool v1;
    uint64_t v2, v3;

    if (r1 == 0) {
        __trap("ud");
    }
    v1 = r1 == 1;
    if (v1) {
        __indirect_jump(__undef64(), /*r1*/ r1);
    }
    __unknown("unlifted mem=rw", /*r1*/ r1, /*out r2*/ &v2);
    v3 = v2 / r1;
    if (v1) __trap("of");
    sub_401000(/*r1*/ v3); /* does not return */
}
"#,
    );
}

/// A jump to the loop tail that C cannot write as `continue` becomes a `goto`; leaving the loop is `break`.
#[test]
fn break_and_goto_in_a_loop() {
    check(
        r#"func @0x1b00 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 0
  jump b1(v1)
b1(v2:64):
  v3:64 = load v2
  v4:64 = const 0
  v5:1 = eq v3, v4
  branch v5, b4, b2
b2:
  v6:64 = const 1
  v7:1 = eq v3, v6
  branch v7, b5, b3
b3:
  store v2, v6
  jump b4
b4:
  v8:64 = const 8
  v9:64 = add v2, v8
  v10:1 = ult v9, v0
  branch v10, b1(v9), b5
b5:
  return [r0=v2]
}"#,
        r#"// 0x1b00 sub_1b00
uint64_t sub_1b00(uint64_t r1)
{
    uint64_t v1, v2, v3;

    v1 = 0;
    for (;;) {
        v2 = *(uint64_u *)v1;
        if (v2 == 0) goto continue_b4;
        if (v2 == 1) break;
        *(uint64_u *)v1 = 1;
    continue_b4:
        v3 = v1 + 8;
        if (v3 < r1) {
            v1 = v3;
        } else {
            break;
        }
    }
    return /*r0*/ v1;
}
"#,
    );
}

/// A cycle entered at two blocks is no loop: labels and gotos.
#[test]
fn irreducible_cycle_uses_labels() {
    check(
        r#"func @0x1c00 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:1 = trunc v0
  branch v1, b1, b2
b1:
  v2:64 = const 1
  v3:64 = add v0, v2
  jump b2
b2:
  v4:64 = const 2
  v5:64 = add v0, v4
  v6:1 = ult v5, v0
  branch v6, b1, b3
b3:
  return [r0=v5]
}"#,
        r#"// 0x1c00 sub_1c00
uint64_t sub_1c00(uint64_t r1)
{
    uint64_t v1;

    if (r1 & 1) {
    L_b1:;
    }
    v1 = r1 + 2;
    if (v1 < r1) goto L_b1;
    return /*r0*/ v1;
}
"#,
    );
}

/// 128-bit values, lane-wise operations, shuffles and floats as named helpers; registers named like generated variables get a suffix.
#[test]
fn wide_and_vector_values() {
    check(
        r#"func @0x1d00 isa=test form=ssa {
b0:
  v0:128 = entryreg v0
  v1:128 = entryreg v1
  v2:128 = add.x32 v0, v1
  v3:128 = shuffle.x32 v2, v0, [3, 2, 1, z]
  v4:64 = trunc v3
  v5:64 = extract v3, 64
  v6:128 = concat v4, v5
  v7:128 = const 0x10000000000000000
  v8:128 = mul v6, v7
  v9:32 = extract v8, 32
  v10:32 = fadd v9, v9
  v11:64 = fconvert v10
  v12:64 = zext v10
  return [r0=v12, v0=v8]
}"#,
        r#"// 0x1d00 sub_1d00
__regs_t sub_1d00(uint128_t v0_, uint128_t v1_)
{
    uint128_t v1, v2;

    v1 = v_shuffle32x4(v_add32x4(v0_, v1_), v0_, 3, 2, 1, -1);
    v2 = (((uint128_t)(uint64_t)v1 << 64) | (uint64_t)(v1 >> 64)) * u128(0x1, 0x0);
    return __regs(/*r0*/ (uint64_t)as_u32(as_f32((uint32_t)(v2 >> 32)) + as_f32((uint32_t)(v2 >> 32))), /*v0*/ v2);
}
"#,
    );
}

struct TestNames;

impl Names for TestNames {
    fn function_name(&self, va: Va) -> Option<&str> {
        match va.0 {
            0x1000 => Some("main_loop"),
            0x401000 => Some("lookup"),
            _ => None,
        }
    }

    fn import_name(&self, va: Va) -> Option<&str> {
        (va.0 == 0x403000).then_some("malloc")
    }

    fn data_name(&self, va: Va) -> Option<&str> {
        (va.0 == 0x404000).then_some("g_table")
    }

    fn string_literal(&self, va: Va) -> Option<&[u8]> {
        (va.0 == 0x405000).then_some(b"hi \"there\"\n")
    }

    fn address_kind(&self, va: Va) -> AddressKind {
        match va.0 {
            0x406000 => AddressKind::Data,
            0x407000 => AddressKind::Code,
            _ => AddressKind::Unknown,
        }
    }
}

const WITH_FACTS: &str = r#"func @0x1000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = entryreg sp
  v3:64 = const 0x405000
  v4:64 = const 0x401000
  v5 = call v4 direct=0x401000 [r1=v3, r2=v0, r3=v1, sp=v2] -> {r0, r1}
  v6:64 = calldef v5, r0
  v7:64 = const 0x10
  v8:64 = add v6, v7
  v9:32 = load v8
  v10:64 = const 0x404000
  v11:64 = const 0x406000
  v12:64 = const 0x407000
  v13:64 = load v12
  v14:64 = add v10, v11
  v15:64 = add v14, v13
  v16:32 = trunc v15
  v17:32 = add v9, v16
  v18:64 = zext v17
  v19:64 = const 0x403000
  v20:64 = load v19
  v21 = call v20 [r1=v18, sp=v2] -> {r0}
  v22:64 = calldef v21, r0
  v23:64 = const 8
  v24:64 = add v2, v23
  return [r0=v22, r1=v0, sp=v24]
}"#;

/// Parameters, result, call arguments, a typed and named value with a record field, names,
/// strings and symbols, likely marks; then the same function in the raw presentation.
#[test]
fn facts_and_names() {
    let params = [
        ParamFact {
            loc: ParamLoc::Reg(R1),
            ty: Some(TypeHint::Int { bits: 64, signed: true }),
            name: Some("count"),
            likely: false,
        },
        ParamFact { loc: ParamLoc::Reg(R2), ty: None, name: None, likely: true },
    ];
    let fields = [FieldFact { offset: 0x10, bits: 32, name: Some("value"), float_name: None, float: false }];
    let structs = [StructFact { name: "node", pointer: None, fields: &fields, vptrs: &[] }];
    let (string, first, call_value, second, sum) =
        (Inst::from_u32(3), Inst::from_u32(5), Inst::from_u32(6), Inst::from_u32(21), Inst::from_u32(18));
    let calls = [
        CallFact {
            call: first,
            args: &[string, Inst::from_u32(0)],
            results: &[R0],
            likely: false,
            open: false,
            unset: &[],
            removable_stores: &[],
            narrow: &[],
            narrow_likely: &[],
            vcall: None,
            this_cast: None,
        },
        CallFact {
            call: second,
            args: &[sum],
            results: &[R0],
            likely: true,
            open: false,
            unset: &[],
            removable_stores: &[],
            narrow: &[],
            narrow_likely: &[],
            vcall: None,
            this_cast: None,
        },
    ];
    let values = [ValueFact {
        value: call_value,
        ty: Some(TypeHint::Ptr { pointee: Some(0) }),
        name: Some("found"),
        likely: false,
    }];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        calls: &calls,
        values: &values,
        structs: &structs,
        notes: &["a note"],
        size: Some(42),
        variadic: false,
        comments: &[],
        frame_names: &[],
        enums: &[],
        enum_inputs: &[],
        enum_fields: &[],
        private_frame: &[],
        class_structs: &[],
        class_joins: &[],
    };
    let text = support::emit_with(WITH_FACTS, &facts, &TestNames, EmitOptions::default());
    assert_eq!(
        text,
        r#"// 0x1000 main_loop (42 bytes)
// a note
// likely: parameter a2 (heuristic)
uint64_t main_loop(int64_t count, uint64_t a2)
{
    struct node *found;

    found = (struct node *)lookup("hi \"there\"\n", count);
    return malloc(found->value + (uint32_t)((uint64_t)&g_table + (uint64_t)&g_406000 + *(uint64_u *)sub_407000)) /* likely */;
}
"#,
        "\n--- got:\n{text}"
    );
    let options = EmitOptions { raw: true, addr_comments: true, ..EmitOptions::default() };
    let text = support::emit_with(WITH_FACTS, &facts, &TestNames, options);
    assert_eq!(
        text,
        r#"// 0x1000 main_loop (42 bytes)
// a note
__regs_t main_loop(uint64_t r1, uint64_t r2)
{
    uint64_t v1;
    uint8_t ret_addr[8]; // in the caller's frame: entry sp + 0
    uint8_t stack_arg_0[8]; // in the caller's frame: entry sp + 8

    v1 = lookup(/*r1*/ "hi \"there\"\n", /*r2*/ r1, /*r3*/ r2, /*sp*/ ret_addr);
    return __regs(/*r0*/ malloc(/*r1*/ *(uint32_u *)(v1 + 16) + (uint32_t)((uint64_t)&g_table + (uint64_t)&g_406000 + *(uint64_u *)sub_407000), /*sp*/ ret_addr), /*r1*/ r1, /*sp*/ (uint64_t)stack_arg_0);
}
"#,
        "\n--- got:\n{text}"
    );
}

/// Every parallel copy of four variables onto themselves (all 256 maps, permutations with
/// cycles and duplicated sources among them) on a loop's back edge behaves like the IR, and a
/// permutation with a cycle costs exactly one temporary per cycle.
#[test]
fn every_parallel_copy_of_four_variables() {
    for map in 0..256u32 {
        let source = |k: u32| (map >> (2 * k)) & 3;
        let args: Vec<String> = (0..4).map(|k| format!("v{}", 10 + source(k))).collect();
        let ir = format!(
            "func @0x1000 isa=test form=ssa {{
             b0:
               v0:64 = entryreg r1
               v1:64 = entryreg r2
               v2:64 = entryreg r3
               v3:64 = const 0
               jump b1(v0, v1, v2, v3, v3)
             b1(v10:64, v11:64, v12:64, v13:64, v14:64):
               v15:64 = const 1
               v16:64 = add v14, v15
               v17:64 = const 4
               v18:64 = mul v10, v17
               v19:64 = add v18, v11
               v20:64 = mul v19, v17
               v21:64 = add v20, v12
               v22:64 = mul v21, v17
               v23:64 = add v22, v13
               store v0, v23
               v24:64 = const 5
               v25:1 = ult v16, v24
               branch v25, b1({}, v16), b2
             b2:
               return [r0=v23]
             }}",
            args.join(", ")
        );
        let text = support::emit(&ir);
        let is_permutation = (0..4).map(source).collect::<std::collections::BTreeSet<_>>().len() == 4;
        if is_permutation {
            let mut cycles = 0;
            let mut seen = [false; 4];
            for start in 0..4 {
                if seen[start as usize] || source(start) == start {
                    continue;
                }
                cycles += 1;
                let mut at = start;
                while !seen[at as usize] {
                    seen[at as usize] = true;
                    at = source(at);
                }
            }
            let prepared = support::prepare(support::parse(&ir));
            let facts = Facts::default();
            let input =
                prepared.input(&fd_ir::test_isa::ABI, &facts, &fd_emit::NoNames, EmitOptions::default());
            let stats = fd_emit::lower(&input, &mut fd_emit::EmitScratch::new());
            assert_eq!(stats.temps, cycles, "map {map:#x}:\n{text}");
        }
    }
}

/// Exit tails the structurer copies (STRUCTURE.md, "Copies"): every occurrence prints the whole
/// block with its address comments, a value defined in the copied block is assigned anew in each
/// occurrence (one declaration), and the copy's parameter gets the copy of the edge entering it.
#[test]
fn copied_exit_tails_print_whole() {
    let ir = r#"func @0x1000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = const 1
  v3:1 = eq v0, v2 ; @0x1001
  branch v3, b1, b3 ; @0x1002
b1:
  store v0, v0 ; @0x1010
  v4:64 = const 2
  v5:1 = eq v1, v4 ; @0x1011
  branch v5, b5(v0), b2 ; @0x1012
b2:
  store v0, v1 ; @0x1020
  jump b8 ; @0x1021
b3:
  store v1, v0 ; @0x1030
  v6:64 = const 3
  v7:1 = eq v1, v6 ; @0x1031
  branch v7, b5(v1), b4 ; @0x1032
b4:
  store v1, v1 ; @0x1040
  jump b8 ; @0x1041
b5(v20:64):
  v8:64 = const 8 ; @0x1050
  v9:64 = add v20, v8 ; @0x1050
  v10:64 = load v9 ; @0x1051
  v11:64 = add v10, v2 ; @0x1052
  v12:1 = ult v11, v20 ; @0x1053
  branch v12, b6, b7 ; @0x1054
b6:
  v16:64 = sub v11, v20 ; @0x1060
  return [r0=v16] ; @0x1061
b7:
  v13:64 = mul v11, v11 ; @0x1070
  return [r0=v13] ; @0x1071
b8:
  v14:64 = const 4
  v15:1 = eq v0, v14 ; @0x1080
  branch v15, b5(v14), b9 ; @0x1081
b9:
  return [r0=v0] ; @0x1090
}"#;
    let options = EmitOptions { addr_comments: true, ..EmitOptions::default() };
    let text = support::emit_with(ir, &Facts::default(), &fd_emit::NoNames, options);
    let prepared = support::prepare(support::parse(ir));
    assert_eq!(fd_structure::Metrics::of(&prepared.func, &prepared.regions).copies, 6);
    assert_eq!(
        text,
        r#"// 0x1000 sub_1000
uint64_t sub_1000(uint64_t r1, uint64_t r2)
{
    uint64_t v1;

    if (r1 == 1) { // 0x1002
        *(uint64_u *)r1 = r1; // 0x1010
        if (r2 == 2) { // 0x1012
            v1 = *(uint64_u *)(r1 + 8) + 1; // 0x1052
            if (v1 < r1) { // 0x1054
                return /*r0*/ v1 - r1; // 0x1061
            }
            return /*r0*/ v1 * v1; // 0x1071
        }
        *(uint64_u *)r1 = r2; // 0x1020
    } else {
        *(uint64_u *)r2 = r1; // 0x1030
        if (r2 == 3) { // 0x1032
            r1 = r2; // 0x1032
            v1 = *(uint64_u *)(r1 + 8) + 1; // 0x1052
            if (v1 < r1) { // 0x1054
                return /*r0*/ v1 - r1; // 0x1061
            }
            return /*r0*/ v1 * v1; // 0x1071
        }
        *(uint64_u *)r2 = r2; // 0x1040
    }
    if (r1 != 4) { // 0x1081
        return /*r0*/ r1; // 0x1090
    }
    v1 = *(uint64_u *)(r1 + 8) + 1; // 0x1052
    if (v1 < r1) { // 0x1054
        return /*r0*/ v1 - r1; // 0x1061
    }
    return /*r0*/ v1 * v1; // 0x1071
}
"#,
        "\n--- got:\n{text}"
    );
}

/// A guarded `do-while` whose guard is the latch test on the entry values prints as `while`: the counter is dead after the loop, the accumulator gets the same copy on both paths.
#[test]
fn rotated_loop_with_entry_copies_is_a_while() {
    check(
        r#"func @0x1000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = const 0
  v3:1 = ult v2, v0
  branch v3, b1(v2, v2), b3(v2)
b1(v4:64, v5:64):
  v6:64 = load v1
  v7:64 = add v5, v6
  v8:64 = const 8
  v9:64 = add v1, v8
  store v9, v7
  v10:64 = const 1
  v11:64 = add v4, v10
  v12:1 = ult v11, v0
  branch v12, b1(v11, v7), b2
b2:
  jump b3(v7)
b3(v13:64):
  return [r0=v13]
}"#,
        r#"// 0x1000 sub_1000
uint64_t sub_1000(uint64_t r1, uint64_t r2)
{
    uint64_t v1, v2;

    v1 = 0;
    v2 = 0;
    while (v1 < r1) {
        v2 = v2 + *(uint64_u *)r2;
        *(uint64_u *)(r2 + 8) = v2;
        v1 = v1 + 1;
    }
    return /*r0*/ v2;
}
"#,
    );
}

/// `if (0 < n) do { i = i + 1 } while (i < n)` is `i = 0; while (i < n)`: the guard is the latch test with the counter replaced by its start.
#[test]
fn rotated_counter_loop_is_a_while() {
    check(
        r#"func @0x2000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = const 0
  v3:1 = ult v2, v0
  branch v3, b1(v2), b3
b1(v4:64):
  v10:64 = const 1
  v11:64 = add v4, v10
  v12:1 = ult v11, v0
  branch v12, b1(v11), b2
b2:
  jump b3
b3:
  return [r0=v0]
}"#,
        r#"// 0x2000 sub_2000
uint64_t sub_2000(uint64_t r1)
{
    uint64_t v1;

    v1 = 0;
    while (v1 < r1) {
        v1 = v1 + 1;
    }
    return /*r0*/ r1;
}
"#,
    );
}

/// A guard and a latch that load through the loop variable: the load is part of both tests.
#[test]
fn rotated_load_loop_is_a_while() {
    check(
        r#"func @0x3000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:8 = load v0
  v3:8 = const 0
  v4:1 = ne v2, v3
  branch v4, b1(v0), b3(v0)
b1(v5:64):
  v6:64 = const 1
  v7:64 = add v5, v6
  v8:8 = load v7
  v9:1 = ne v8, v3
  branch v9, b1(v7), b3(v7)
b3(v10:64):
  v11:64 = sub v10, v0
  return [r0=v11]
}"#,
        r#"// 0x3000 sub_3000
uint64_t sub_3000(uint64_t r1)
{
    uint64_t v1;

    v1 = r1;
    while (*(uint8_t *)v1 != 0) {
        v1 = v1 + 1;
    }
    return /*r0*/ v1 - r1;
}
"#,
    );
}

/// A guard on another value than the latch tests stays an `if` around a `do-while`.
#[test]
fn guard_on_another_value_keeps_the_do_while() {
    let text = support::emit(
        "func @0x1000 isa=test form=ssa {
         b0:
           v0:64 = entryreg r1
           v1:64 = entryreg r2
           v2:64 = const 0
           v3:1 = ult v2, v1
           branch v3, b1(v2), b3
         b1(v4:64):
           v10:64 = const 1
           v11:64 = add v4, v10
           v12:1 = ult v11, v0
           branch v12, b1(v11), b2
         b2:
           jump b3
         b3:
           return [r0=v0]
         }",
    );
    assert!(text.contains("if (r2 > 0) {") && text.contains("} while (v1 < r1);"), "{text}");
}

/// Rotated loops in many variants (comparison, start value, a value live after the loop, a
/// test through memory, a guard on the swapped operands): every one behaves like its IR (the
/// AST check), and the ones whose guard is the latch test become `while` loops.
#[test]
fn rotated_loop_variants() {
    let mut rotated = 0;
    for cc in ["ult", "slt", "ne", "sle"] {
        for start_input in [false, true] {
            for live_after in [false, true] {
                for through_memory in [false, true] {
                    for swapped_guard in [false, true] {
                        let start = if start_input { "v1" } else { "v2" };
                        // The tested value: the counter itself or the byte it points to.
                        let (guard_value, latch_value, loads) = if through_memory {
                            ("v20", "v21", format!("  v20:64 = load {start}\n"))
                        } else {
                            (start, "v11", String::new())
                        };
                        let latch_load = if through_memory { "  v21:64 = load v11\n" } else { "" };
                        let guard = if swapped_guard {
                            let swapped = match cc {
                                "ult" => "ugt",
                                "slt" => "sgt",
                                "sle" => "sge",
                                other => other,
                            };
                            format!("v3:1 = {swapped} v0, {guard_value}")
                        } else {
                            format!("v3:1 = {cc} {guard_value}, v0")
                        };
                        let result = if live_after { "v13" } else { "v0" };
                        let ir = format!(
                            "func @0x1000 isa=test form=ssa {{
                             b0:
                               v0:64 = entryreg r1
                               v1:64 = entryreg r2
                               v2:64 = const 0
                             {loads}  {guard}
                               branch v3, b1({start}, v2), b3(v2)
                             b1(v4:64, v5:64):
                               store v4, v5
                               v10:64 = const 1
                               v11:64 = add v4, v10
                               v7:64 = add v5, v11
                             {latch_load}  v12:1 = {cc} {latch_value}, v0
                               branch v12, b1(v11, v7), b2
                             b2:
                               jump b3(v7)
                             b3(v13:64):
                               return [r0={result}]
                             }}"
                        );
                        let text = support::emit(&ir);
                        rotated += usize::from(!text.contains("do {"));
                    }
                }
            }
        }
    }
    assert_eq!(rotated, 64);
}

/// A constant the code loads from or stores to is an address by that use: with a resolver that
/// knows the address is data, it prints as `&g_<hex>` (cast where an integer is needed).
#[test]
fn accessed_constant_addresses_are_named() {
    struct Mapped;
    impl Names for Mapped {
        fn accessed_address(&self, va: Va) -> AddressKind {
            if (0x20a0..0x3000).contains(&va.0) { AddressKind::Data } else { AddressKind::Unknown }
        }
    }
    let text = support::emit_with(
        "func @0x1000 isa=test form=ssa {
         b0:
           v0:64 = const 0x20a0
           v1:64 = load v0
           v2:64 = const 0x20b0
           store v2, v1
           v3:64 = const 0x20c0
           return [r0=v3]
         }",
        &Facts::default(),
        &Mapped,
        EmitOptions::default(),
    );
    assert!(text.contains("*(uint64_u *)&g_20b0 = *(uint64_u *)&g_20a0;"), "{text}");
    // Only used as a number: stays a number.
    assert!(text.contains("return /*r0*/ 8384;"), "{text}");
}

/// The interface facts the analysis gives beyond values: a variadic definition, a parameter
/// narrower than its register (declared with its width only while nothing reads more), an
/// argument not found written, and a prepared stack-argument store the argument list states.
#[test]
fn variadic_narrow_unset_and_prepared_stores() {
    const IR: &str = "func @0x1000 isa=test form=ssa {
         b0:
           v0:64 = entryreg r1
           v1:64 = entryreg r2
           v2:64 = entryreg sp
           v3:32 = trunc v0
           v4:32 = const 7
           v5:32 = mul v3, v4
           v6:64 = zext v5
           v7:64 = const 0xfffffffffffffff0
           v8:64 = add v2, v7
           store v8, v6
           v9:64 = const 0x401000
           v10 = call v9 direct=0x401000 [r1=v1, sp=v8] -> {r0}
           v11:64 = calldef v10, r0
           v12:64 = add v11, v1
           v13:64 = const 8
           v14:64 = add v2, v13
           return [r0=v12, sp=v14]
         }";
    let params = [
        ParamFact {
            loc: ParamLoc::Reg(R1),
            ty: Some(TypeHint::Int { bits: 32, signed: true }),
            name: None,
            likely: false,
        },
        // Read whole: keeps its register's width.
        ParamFact {
            loc: ParamLoc::Reg(R2),
            ty: Some(TypeHint::Int { bits: 32, signed: false }),
            name: None,
            likely: false,
        },
    ];
    let unset = [fd_emit::UnsetArg {
        position: 1,
        loc: ParamLoc::Reg(fd_ir::test_isa::R3),
        noarg: false,
        slot: None,
    }];
    let (call, value, store) = (Inst::from_u32(11), Inst::from_u32(6), Inst::from_u32(9));
    let stores = [store];
    let calls = [CallFact {
        call,
        args: &[Inst::from_u32(1), value],
        results: &[R0],
        likely: false,
        open: false,
        unset: &unset,
        removable_stores: &stores,
        narrow: &[],
        narrow_likely: &[],
        vcall: None,
        this_cast: None,
    }];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        calls: &calls,
        variadic: true,
        ..Facts::default()
    };
    let text = support::emit_with(IR, &facts, &fd_emit::NoNames, EmitOptions::default());
    assert_eq!(
        text,
        "// 0x1000 sub_1000
uint64_t sub_1000(int32_t a1, uint64_t a2, ...)
{
    return sub_401000(a2, __noarg, (uint32_t)(a1 * 7)) + a2;
}
",
        "\n--- got:\n{text}"
    );
}

/// A stack argument that is the content of a frame slot at the call (two paths store different
/// values there) prints as the slot's variable, and a stack position the callee does not read,
/// with nothing stored, as `__noarg`.
#[test]
fn stack_argument_as_the_slot_variable() {
    const IR: &str = "func @0x1000 isa=test form=ssa {
         b0:
           v0:64 = entryreg r1
           v1:64 = entryreg sp
           v2:64 = const 0xfffffffffffffff0
           v3:64 = add v1, v2
           v4:64 = const 0
           v5:1 = icmp.eq v0, v4
           branch v5, b1, b2
         b1:
           store v3, v0
           jump b3
         b2:
           store v3, v4
           jump b3
         b3:
           v6:64 = const 0x401000
           v7 = call v6 direct=0x401000 [r1=v0, sp=v3] -> {r0}
           v8:64 = calldef v7, r0
           v9:64 = const 8
           v10:64 = add v1, v9
           return [r0=v8, sp=v10]
         }";
    let unset = [
        fd_emit::UnsetArg { position: 1, loc: ParamLoc::Stack(8), noarg: false, slot: Some((-16, 8)) },
        fd_emit::UnsetArg { position: 1, loc: ParamLoc::Stack(16), noarg: true, slot: None },
    ];
    let calls = [CallFact {
        call: Inst::from_u32(12),
        args: &[Inst::from_u32(0)],
        results: &[R0],
        likely: false,
        open: false,
        unset: &unset,
        removable_stores: &[],
        narrow: &[],
        narrow_likely: &[],
        vcall: None,
        this_cast: None,
    }];
    let params = [ParamFact { loc: ParamLoc::Reg(R1), ty: None, name: None, likely: false }];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        calls: &calls,
        ..Facts::default()
    };
    let text = support::emit_with(IR, &facts, &fd_emit::NoNames, EmitOptions::default());
    assert!(text.contains("sub_401000(a1, local_10, __noarg)"), "\n--- got:\n{text}");
}

/// A load that the three stack parameters it touches cover, and later a store across the last
/// two: the store makes those two frame locations, and then the load reaches past the first, so
/// it becomes one too. dav1d's hand-written AVX2 code in SumatraPDF (`vinserti128 ymm2, ymm2,
/// [rsp+2Bh], 1` before `vmovdqa [rsp+30h], xmm0`) printed `*(uint128_u *)((uint8_t *)&a5 + 3)`,
/// a 16-byte read of an 8-byte parameter, when the parameters were decided in one pass.
#[test]
fn stack_parameters_left_as_frame_locations_to_a_fixpoint() {
    const IR: &str = "func @0x2100 isa=test form=ssa {
         b0:
           v0:64 = entryreg sp
           v1:64 = const 11
           v2:64 = add v0, v1
           v3:128 = load v2
           v4:64 = const 16
           v5:64 = add v0, v4
           store v5, v3
           v6:64 = trunc v3
           v7:64 = const 8
           v8:64 = add v0, v7
           return [r0=v6, sp=v8]
         }";
    let param = |offset| ParamFact { loc: ParamLoc::Stack(offset), ty: None, name: None, likely: false };
    let params = [param(8), param(16), param(24)];
    let facts = Facts { params: Some(&params), ..Facts::default() };
    let text = support::emit_with(IR, &facts, &fd_emit::NoNames, EmitOptions::default());
    assert!(text.contains("stack_arg_"), "\n--- got:\n{text}");
    assert!(!text.contains("&a1"), "\n--- got:\n{text}");
}

/// MSVC's `mov dl, 1` after a call that left something in the register: the callee reads only the
/// low byte (`CallFact::narrow`), so the argument is that byte; a result written as a byte
/// (`mov al, 1`) of an 8-bit result fact returns the byte; a variable read only through its low
/// byte is a byte. The AST check compares the low bits the callee and the caller read.
#[test]
fn narrow_arguments_results_and_variables() {
    const IR: &str = "func @0x2000 isa=test form=ssa {
         b0:
           v0:64 = entryreg r1
           v1:64 = entryreg sp
           v2:64 = const 0x401000
           v3 = call v2 direct=0x401000 [r1=v0, sp=v1] -> {r0} clobbers {r2}
           v4:64 = calldef v3, r0
           v5:64 = undef.clobber r2
           v6:8 = const 1
           v7:64 = insert v5, v6, 0
           v8 = call v2 direct=0x401000 [r1=v4, r2=v7, sp=v1] -> {r0}
           v9:64 = calldef v8, r0
           v10:8 = trunc v9
           v11:8 = const 0
           v12:1 = eq v10, v11
           branch v12, b1, b2
         b1:
           v13:8 = const 0
           v14:64 = insert v9, v13, 0
           jump b3(v14)
         b2:
           v15:8 = const 1
           v16:64 = insert v9, v15, 0
           jump b3(v16)
         b3(v17:64):
           return [r0=v17, sp=v1]
         }";
    let (first, second) = (Inst::from_u32(3), Inst::from_u32(8));
    let calls = [
        CallFact {
            call: first,
            args: &[Inst::from_u32(0)],
            results: &[R0],
            likely: false,
            open: false,
            unset: &[],
            removable_stores: &[],
            narrow: &[],
            narrow_likely: &[],
            vcall: None,
            this_cast: None,
        },
        CallFact {
            call: second,
            args: &[Inst::from_u32(4), Inst::from_u32(7)],
            results: &[R0],
            likely: false,
            open: false,
            unset: &[],
            removable_stores: &[],
            narrow: &[(R2, 8)],
            narrow_likely: &[],
            vcall: None,
            this_cast: None,
        },
    ];
    let params = [ParamFact { loc: ParamLoc::Reg(fd_ir::test_isa::R1), ty: None, name: None, likely: false }];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: Some(TypeHint::Bits(8)), bits: 0, likely: false }),
        calls: &calls,
        ..Facts::default()
    };
    let text = support::emit_with(IR, &facts, &fd_emit::NoNames, EmitOptions::default());
    assert_eq!(
        text,
        "// 0x2000 sub_2000
uint8_t sub_2000(uint64_t a1)
{
    uint64_t v1;
    uint8_t v2;

    v1 = sub_401000(sub_401000(a1), 1);
    if ((uint8_t)v1 == 0) {
        v2 = 0;
    } else {
        v2 = 1;
    }
    return v2;
}
",
        "\n--- got:\n{text}"
    );
}

/// A call's result inlined into the arguments of the next call, next to a load in a narrowed
/// argument: C leaves the order of the two open, and the load comes after the call in the code
/// (the call may write that memory). The narrowed argument is the low part of its snapshot
/// value, an operand the snapshot does not hold, so the rule that keeps an inlined call alone
/// with loads and divisions must look at the operands as printed (node,
/// `ObjectStatsCollectorImpl::RecordVirtualExternalStringDetails`: the AST check failed).
#[test]
fn a_call_is_not_inlined_next_to_a_load_in_a_narrowed_argument() {
    const IR: &str = "func @0x2050 isa=test form=ssa {
         b0:
           v0:64 = entryreg r1
           v1:64 = entryreg sp
           v2:64 = const 0x401000
           v3 = call v2 direct=0x401000 [r1=v0, sp=v1] -> {r0}
           v4:64 = calldef v3, r0
           v5:64 = load v0
           v6:32 = trunc v5
           v7:64 = zext v6
           v8:64 = const 0x402000
           tailcall v8 direct=0x402000 [r1=v7, r2=v4, sp=v1]
         }";
    let fact = |call: u32, args: &'static [Inst], narrow: &'static [(fd_ir::RegId, u16)]| CallFact {
        call: Inst::from_u32(call),
        args,
        results: &[R0],
        likely: false,
        open: false,
        unset: &[],
        removable_stores: &[],
        narrow,
        narrow_likely: &[],
        vcall: None,
        this_cast: None,
    };
    const FIRST: [Inst; 1] = [Inst::from_u32(0)];
    const SECOND: [Inst; 2] = [Inst::from_u32(7), Inst::from_u32(4)];
    let calls = [fact(3, &FIRST, &[]), fact(9, &SECOND, &[(R1, 32)])];
    let params = [ParamFact { loc: ParamLoc::Reg(R1), ty: None, name: None, likely: false }];
    let facts = Facts { params: Some(&params), calls: &calls, ..Facts::default() };
    let text = support::emit_with(IR, &facts, &fd_emit::NoNames, EmitOptions::default());
    assert_eq!(
        support::body(&text),
        "    v1 = sub_401000(a1);\n    return sub_402000((uint32_t)*(uint64_u *)a1, v1);\n",
        "\n--- got:\n{text}"
    );
}

/// A `double` kept in the low lane of a 128-bit register across a loop (`insert128(v, x, 0, 64)`
/// read only as its low 64 bits): the variable is a `double`, and the old lane is no read.
#[test]
fn a_double_in_a_vector_register_is_a_double() {
    check(
        "func @0x2100 isa=test form=ssa {
         b0:
           v0:64 = entryreg r1
           v1:128 = const 0
           jump b1(v1, v0)
         b1(v2:128, v3:64):
           v4:64 = trunc v2
           v5:64 = const 0x3ff0000000000000
           v6:64 = fadd v4, v5
           v7:128 = insert v2, v6, 0
           v8:64 = const 1
           v9:64 = sub v3, v8
           v10:64 = const 0
           v11:1 = eq v9, v10
           branch v11, b2, b1(v7, v9)
         b2:
           v12:64 = trunc v7
           return [r0=v12]
         }",
        "// 0x2100 sub_2100
uint64_t sub_2100(uint64_t r1)
{
    double v1;

    v1 = 0.0;
    do {
        v1 = v1 + 1.0;
        r1 = r1 - 1;
    } while (r1 != 0);
    return /*r0*/ as_u64(v1);
}
",
    );
}

/// A UTF-16 string the resolver knows prints as a `u"..."` literal, every unit outside printable
/// ASCII as `\x` and four digits, closed and reopened before a hex digit; a call of a thunk that
/// only jumps names its target.
#[test]
fn wide_strings_and_jump_thunks() {
    struct Wide;
    impl Names for Wide {
        fn wide_literal(&self, va: Va) -> Option<&[u8]> {
            // "é1" then "a\"b"
            (va.0 == 0x405000).then_some(&[0xe9, 0, b'1', 0, b'a', 0, b'"', 0, b'b', 0][..])
        }
        fn forwards_to(&self, va: Va) -> Option<Va> {
            (va.0 == 0x401000).then_some(Va(0x402000))
        }
        fn function_name(&self, va: Va) -> Option<&str> {
            (va.0 == 0x402000).then_some("target")
        }
    }
    let text = support::emit_with(
        "func @0x2200 isa=test form=ssa {
         b0:
           v0:64 = entryreg sp
           v1:64 = const 0x405000
           v2:64 = const 0x401000
           v3 = call v2 direct=0x401000 [r1=v1, sp=v0] -> {r0}
           v4:64 = calldef v3, r0
           return [r0=v4]
         }",
        &Facts::default(),
        &Wide,
        EmitOptions::default(),
    );
    assert!(text.contains(r#"target(/*r1*/ u"\x00e9" u"1a\"b")"#), "{text}");
}

/// Virtual calls (CLASSES.md part 2): a call through slot 3 of the object in `r1` (its
/// vtable pointer at offset 0), the vtable pointer read once more into a variable (slot 1 then
/// prints through the vtable type), and a vtable pointer stored.
const VIRTUAL: &str = r#"func @0x1000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg sp
  v2:64 = load v0
  v3:64 = const 24
  v4:64 = add v2, v3
  v5:64 = load v4
  v6 = call v5 [r1=v0, sp=v1] -> {r0}
  v7:64 = calldef v6, r0
  v8:64 = load v0
  v9:64 = const 0x5000
  store v0, v9
  v10:64 = const 8
  v11:64 = add v8, v10
  v12:64 = load v11
  v13 = call v12 [r1=v0, sp=v1] -> {r0}
  v14:64 = calldef v13, r0
  v15:64 = add v7, v14
  v16:64 = add v15, v8
  return [r0=v16, sp=v1]
}"#;

struct VtableNames;

impl Names for VtableNames {
    fn vtable_slot(&self, table: u32, slot: u32) -> Option<&str> {
        (table == 7 && slot == 3).then_some("vf3_get")
    }

    fn vtable_type(&self, table: u32) -> Option<&str> {
        (table == 7).then_some("Shape_vtbl")
    }

    fn function_name(&self, va: Va) -> Option<&str> {
        (va.0 == 0x7000).then_some("Rect__get")
    }
}

#[test]
fn virtual_calls_print_through_the_class_or_generically() {
    // The store has an id of its own: `v13` is instruction 14.
    let (first, second) = (Inst::from_u32(6), Inst::from_u32(14));
    let vcall = |call, slot, resolved| CallFact {
        call,
        args: &[],
        results: &[R0],
        likely: true,
        open: false,
        unset: &[],
        removable_stores: &[],
        narrow: &[],
        narrow_likely: &[],
        vcall: Some(fd_emit::VcallFact { slot, resolved, table: Some(7) }),
        this_cast: None,
    };
    let vptrs = [fd_emit::VptrFact { offset: 0, member: "vt", table: 7, slots: 4 }];
    let structs = [StructFact { name: "Shape", pointer: None, fields: &[], vptrs: &vptrs }];
    let params = [ParamFact {
        loc: ParamLoc::Reg(R1),
        ty: Some(TypeHint::Ptr { pointee: Some(0) }),
        name: Some("this"),
        likely: false,
    }];
    let calls = [vcall(first, 3, None), vcall(second, 1, None)];
    let args = [
        CallFact { args: &[Inst::from_u32(0)], ..calls[0] },
        CallFact { args: &[Inst::from_u32(0)], ..calls[1] },
    ];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        calls: &args,
        structs: &structs,
        ..Facts::default()
    };
    let text = support::emit_with(VIRTUAL, &facts, &VtableNames, EmitOptions::default());
    assert!(text.contains("this->vt->vf3_get(this) /* likely */"), "{text}");
    assert!(
        text.contains("this->vt = (void *)0x5000;") || text.contains("this->vt = (void *)20480;"),
        "{text}"
    );
    assert!(text.contains("((struct Shape_vtbl *)v") && text.contains(")->vf1(this)"), "{text}");
    // Without the class: the generic forms.
    let untyped = Facts { params: None, structs: &[], ..facts };
    let text = support::emit_with(VIRTUAL, &untyped, &VtableNames, EmitOptions::default());
    assert!(text.contains("VCALL(r1, 3)(r1)"), "{text}");
    // A proven receiver: the one target, marked.
    let mut known = args;
    known[0].vcall = Some(fd_emit::VcallFact { slot: 3, resolved: Some(Va(0x7000)), table: Some(7) });
    let resolved = Facts { calls: &known, ..facts };
    let text = support::emit_with(VIRTUAL, &resolved, &VtableNames, EmitOptions::default());
    assert!(text.contains("Rect__get(this) /* virtual call, resolved"), "{text}");
}

/// A project's facts (PROJECT.md): comments above the statements of their addresses (once, and
/// none for an address no statement carries), names of frame objects, member paths and a named
/// float member of a structure, a pointer type spelled as the project writes it.
#[test]
fn project_comments_frame_names_members_and_spelled_pointers() {
    let ir = r#"func @0x1800 isa=test form=ssa {
b0:
  v0:64 = entryreg sp ; @0x1800
  v1:64 = entryreg r1 ; @0x1800
  v2:64 = entryreg r2 ; @0x1800
  v3:64 = const 0xfffffffffffffff0 ; @0x1804
  v4:64 = add v0, v3 ; @0x1804
  store v4, v1 ; @0x1804
  v5:64 = const 0x401000 ; @0x1808
  v6 = call v5 direct=0x401000 [r1=v4, sp=v4] -> {r0} ; @0x1808
  v7:64 = const 8 ; @0x180c
  v8:64 = add v1, v7 ; @0x180c
  v9:32 = load v8 ; @0x180c
  v10:64 = const 12 ; @0x1810
  v11:64 = add v1, v10 ; @0x1810
  v12:32 = load v11 ; @0x1810
  v13:32 = fadd v12, v12 ; @0x1810
  store v11, v13 ; @0x1814
  v14:64 = zext v9 ; @0x1818
  v15:64 = const 8 ; @0x1818
  v16:64 = add v0, v15 ; @0x1818
  return [r0=v14, sp=v16] ; @0x1818
}"#;
    let fields = [
        FieldFact { offset: 8, bits: 32, name: Some("pos.x_bits"), float_name: None, float: false },
        FieldFact { offset: 12, bits: 32, name: Some("pos.y_bits"), float_name: Some("pos.y"), float: true },
    ];
    let structs = [
        StructFact { name: "Player", pointer: None, fields: &fields, vptrs: &[] },
        StructFact { name: "", pointer: Some("const char *"), fields: &[], vptrs: &[] },
    ];
    let params = [
        ParamFact {
            loc: ParamLoc::Reg(R1),
            ty: Some(TypeHint::Ptr { pointee: Some(0) }),
            name: Some("player"),
            likely: false,
        },
        ParamFact {
            loc: ParamLoc::Reg(R2),
            ty: Some(TypeHint::Ptr { pointee: Some(1) }),
            name: Some("label"),
            likely: false,
        },
    ];
    let comments = [
        (Va(0x1804), "keep the player for the callback"),
        (Va(0x180c), "two lines:\nthe x coordinate"),
        (Va(0x1900), "no statement here"),
    ];
    let facts = Facts {
        params: Some(&params),
        structs: &structs,
        comments: &comments,
        frame_names: &[(-16, "saved")],
        ..Facts::default()
    };
    let text = support::emit_with(ir, &facts, &TestNames, EmitOptions::default());
    assert_eq!(
        text,
        r#"// 0x1800 sub_1800
uint64_t sub_1800(struct Player *player, const char *label)
{
    uint32_t v1;
    float v2;
    uint64_t saved;

    // keep the player for the callback
    saved = (uint64_t)player;
    lookup(/*r1*/ &saved);
    // two lines:
    // the x coordinate
    v1 = player->pos.x_bits;
    v2 = player->pos.y;
    player->pos.y = v2 + v2;
    return /*r0*/ v1;
}
"#,
        "\n--- got:\n{text}"
    );
}

/// A project's enum (PROJECT.md): an input of its type compared with a constant prints the
/// constant's name, a flags enum the names that make it; a value no name has stays a number.
#[test]
fn enum_constants_print_by_name() {
    let ir = r#"func @0x1300 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:32 = trunc v0
  v3:32 = const 2
  v4:1 = eq v2, v3
  branch v4, b1, b2
b1:
  v5:32 = trunc v1
  v6:32 = const 5
  v7:1 = eq v5, v6
  branch v7, b3, b2
b2:
  v8:32 = const 9
  v9:1 = ne v2, v8
  branch v9, b3, b4
b3:
  v10:64 = const 1
  return [r0=v10]
b4:
  v11:64 = const 0
  return [r0=v11]
}"#;
    let modes = [(0, "IDLE"), (1, "RUN"), (2, "STOP")];
    let flags = [(1, "A"), (4, "C"), (8, "D")];
    let enums = [EnumFact { values: &modes, flags: false }, EnumFact { values: &flags, flags: true }];
    let params = [
        ParamFact {
            loc: ParamLoc::Reg(R1),
            ty: Some(TypeHint::Int { bits: 32, signed: false }),
            name: Some("mode"),
            likely: false,
        },
        ParamFact {
            loc: ParamLoc::Reg(R2),
            ty: Some(TypeHint::Int { bits: 32, signed: false }),
            name: Some("mask"),
            likely: false,
        },
    ];
    let facts =
        Facts { params: Some(&params), enums: &enums, enum_inputs: &[(R1, 0), (R2, 1)], ..Facts::default() };
    let text = support::emit_with(ir, &facts, &TestNames, EmitOptions::default());
    assert!(text.contains("mode == STOP"), "{text}");
    assert!(text.contains("mask == (A | C)"), "{text}");
    assert!(text.contains("mode != 9"), "{text}");
    let mut out = String::new();
    assert!(!enums[1].spell(2, &mut out) && !enums[1].spell(0x8000_0000, &mut out) && out.is_empty());
}

/// A `likely` fact never changes the computation the text shows (`check_likely`): a `likely`
/// void that hides a sum computed in a loop for the result fails the check; the same function
/// printed with its result passes, and so does a `likely` void whose result register holds only
/// a leftover.
#[test]
fn a_likely_void_may_not_hide_a_computation() {
    use fd_emit::{LikelyScratch, NoNames, ResultFact, check_likely};
    let sum = r#"func @0x1100 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 0
  jump b1(v1, v1)
b1(v2:64, v3:64):
  v4:1 = ult v2, v0
  branch v4, b2, b3
b2:
  v5:64 = add v3, v2
  v6:64 = const 1
  v7:64 = add v2, v6
  jump b1(v7, v5)
b3:
  return [r0=v3]
}"#;
    let prepared = support::prepare(support::parse(sum));
    let void =
        Facts { result: Some(ResultFact { regs: &[], ty: None, bits: 0, likely: true }), ..Facts::default() };
    let input = prepared.input(&fd_ir::test_isa::ABI, &void, &NoNames, EmitOptions::default());
    let error = check_likely(&input, &mut LikelyScratch::default()).expect_err("the sum is hidden");
    assert!(error.contains("add"), "{error}");
    // The check on the lowering just printed says the same, names the result, and the text
    // printed with the result taken back shows the sum and passes.
    let mut scratch = fd_emit::EmitScratch::new();
    let mut text = String::new();
    fd_emit::emit(&input, &mut text, &mut scratch);
    let mut likely = LikelyScratch::default();
    let error = fd_emit::check_likely_lowered(&input, &scratch, &mut likely).expect_err("the sum is hidden");
    assert!(error.contains("add"), "{error}");
    let (calls, result) = fd_emit::withdrawn(&likely);
    assert!(result && calls.iter().all(|&c| !c));
    let calls = calls.to_vec();
    let mut withdrawn = String::new();
    fd_emit::with_withdrawn_facts(&input, &mut likely, (&calls, true), |input| {
        fd_emit::emit(input, &mut withdrawn, &mut scratch);
        fd_emit::check_likely_lowered(input, &scratch, &mut LikelyScratch::default())
            .expect("nothing hidden");
    });
    assert!(withdrawn.contains("v2 + v1") && !text.contains("v2 + v1"), "{text}\n---\n{withdrawn}");
    let value = Facts {
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: true }),
        ..Facts::default()
    };
    let input = prepared.input(&fd_ir::test_isa::ABI, &value, &NoNames, EmitOptions::default());
    check_likely(&input, &mut LikelyScratch::default()).expect("the sum is printed");
    let leftover = r#"func @0x1200 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r0
  v2:64 = const 8
  store v0, v2
  return [r0=v1]
}"#;
    let prepared = support::prepare(support::parse(leftover));
    let input = prepared.input(&fd_ir::test_isa::ABI, &void, &NoNames, EmitOptions::default());
    check_likely(&input, &mut LikelyScratch::default()).expect("nothing is hidden");
    let mut scratch = fd_emit::EmitScratch::new();
    fd_emit::emit(&input, &mut String::new(), &mut scratch);
    fd_emit::check_likely_lowered(&input, &scratch, &mut LikelyScratch::default())
        .expect("nothing is hidden");
}

/// The readability rules of EMIT.md section 2, on one function: byte arithmetic on a `void *`,
/// pointers through `ptr_u`, conversions C makes left implicit, a store of two halves printed as
/// two stores, a division kept only for a trap its quotient's division repeats left out, a
/// parameter that is only called declared `fn_t`.
#[test]
fn conversions_c_makes_print_without_casts() {
    let ir = r#"func @0x2000 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = entryreg r3
  v3:64 = entryreg r4
  v4:32 = trunc v1
  v5:64 = zext v4
  v6:64 = add v0, v5
  v7:8 = load v6
  v8:32 = zext v7
  v9:64 = load v0
  store v2, v0
  v10:64 = udiv v1, v9
  v11:64 = urem v1, v9
  v12:128 = concat v1, v10
  v13:64 = const 16
  v14:64 = add v2, v13
  store v14, v12
  v15:64 = const 0
  v16:1 = eq v3, v15
  branch v16, b2, b1
b1:
  v17 = call v3 [r1=v0, sp=v15] -> {}
  jump b2
b2:
  v18:64 = zext v8
  v19:64 = add v18, v9
  return [r0=v19]
}"#;
    let params = [
        ParamFact {
            loc: ParamLoc::Reg(R1),
            ty: Some(TypeHint::Ptr { pointee: None }),
            name: None,
            likely: false,
        },
        ParamFact { loc: ParamLoc::Reg(R2), ty: None, name: None, likely: false },
        ParamFact {
            loc: ParamLoc::Reg(R3),
            ty: Some(TypeHint::Ptr { pointee: None }),
            name: None,
            likely: false,
        },
        ParamFact { loc: ParamLoc::Reg(R4), ty: None, name: None, likely: false },
    ];
    let call = Inst::from_u32(20);
    let calls = [CallFact {
        call,
        args: &[Inst::from_u32(0)],
        results: &[],
        likely: false,
        open: false,
        unset: &[],
        removable_stores: &[],
        narrow: &[],
        narrow_likely: &[],
        vcall: None,
        this_cast: None,
    }];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        calls: &calls,
        ..Facts::default()
    };
    let text = support::emit_with(ir, &facts, &TestNames, EmitOptions::default());
    let expected = r#"// 0x2000 sub_2000
uint64_t sub_2000(void *a1, uint64_t a2, void *a3, fn_t a4)
{
    uint32_t v1;
    uint64_t v2;

    v1 = *(uint8_t *)(a1 + (uint32_t)a2);
    v2 = *(uint64_u *)a1;
    *(ptr_u *)a3 = a1;
    *(uint64_u *)(a3 + 16) = a2 / v2;
    *(uint64_u *)(a3 + 24) = a2;
    if (a4 != NULL) {
        a4(a1);
    }
    return v1 + v2;
}
"#;
    assert_eq!(text, expected, "\n--- got:\n{text}");
}

/// An array that is only addressed ends before the slots only the function's own accesses reach
/// (saved registers, premise P8(b)); a pointer variable without a structure that the text
/// converts more often than it uses as a pointer is declared an integer.
#[test]
fn frame_objects_stop_at_saved_registers_and_untyped_pointers_vote() {
    let ir = r#"func @0x2100 isa=test form=ssa {
b0:
  v0:64 = entryreg sp
  v1:64 = entryreg r1
  v2:64 = const 0xffffffffffffffa8
  v3:64 = add v0, v2
  v4:64 = const 0xffffffffffffff80
  v5:64 = add v0, v4
  v6:64 = const 0x401000
  v7 = call v6 direct=0x401000 [r1=v3, sp=v5] -> {r0}
  v8:64 = load v1
  v9:64 = const 0xfff
  v10:64 = and v8, v9
  v11:64 = const 4
  v12:64 = shl v10, v11
  v13:64 = add v12, v10
  return [r0=v13]
}"#;
    let params = [ParamFact { loc: ParamLoc::Reg(R1), ty: None, name: None, likely: false }];
    let values = [ValueFact {
        value: Inst::from_u32(10),
        ty: Some(TypeHint::Ptr { pointee: None }),
        name: None,
        likely: true,
    }];
    let facts = Facts {
        params: Some(&params),
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        values: &values,
        private_frame: &[(-0x30, 0x30)],
        ..Facts::default()
    };
    let text = support::emit_with(ir, &facts, &TestNames, EmitOptions::default());
    let expected = r#"// 0x2100 sub_2100
uint64_t sub_2100(uint64_t a1)
{
    uint64_t v1;
    uint8_t local_58[40];

    lookup(/*r1*/ local_58);
    v1 = *(uint64_u *)a1 & 0xfff;
    return (v1 << 4) + v1;
}
"#;
    assert_eq!(text, expected, "\n--- got:\n{text}");
}

/// A bottom-tested counter whose test the simplifier wrote on the value before the step
/// (`(i + 1) != 5` became `i != 4`): the step goes in front of the test, which reads the
/// stepped value (`i != 5`), rather than into an arm (`if (i != 4) i = i + 1; else break;`).
#[test]
fn stepped_counter_is_a_do_while() {
    check(
        r#"func @0x1200 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:32 = const 1
  jump b1(v1)
b1(v2:32):
  v3:32 = trunc v0
  v4:32 = add v3, v2
  store v0, v4
  v5:32 = const 4
  v6:1 = ne v2, v5
  v7:32 = const 1
  v8:32 = add v2, v7
  branch v6, b1(v8), b2
b2:
  return []
}"#,
        r#"// 0x1200 sub_1200
void sub_1200(uint64_t r1)
{
    uint32_t v1;

    v1 = 1;
    do {
        *(uint32_u *)r1 = (uint32_t)r1 + v1;
        v1 = v1 + 1;
    } while (v1 != 5);
    return;
}
"#,
    );
    // The counter is read after the loop: the step stays in the arm that repeats.
    let text = support::emit(
        r#"func @0x1200 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:32 = const 1
  jump b1(v1)
b1(v2:32):
  v3:32 = trunc v0
  v4:32 = add v3, v2
  store v0, v4
  v5:32 = const 4
  v6:1 = ne v2, v5
  v7:32 = const 1
  v8:32 = add v2, v7
  branch v6, b1(v8), b2
b2:
  v9:64 = zext v2
  return [r0=v9]
}"#,
    );
    assert!(
        text.contains("for (;;)") && text.contains("v1 = v1 + 1;\n        } else {\n            break;"),
        "{text}"
    );
}

/// A list walked to its end, rotated by the compiler: the loop's way back assigns the cursor
/// from the next element, which the test reads; with the copy in front of the test the test
/// reads the cursor, and the guard in front of the loop makes it a `while`.
#[test]
fn walked_list_is_a_while() {
    check(
        r#"func @0x1300 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = load v0
  v2:64 = const 0
  v3:1 = eq v1, v2
  branch v3, b3, b1(v0)
b1(v4:64):
  store v4, v4
  v5:64 = const 16
  v6:64 = add v4, v5
  v7:64 = load v6
  v8:1 = ne v7, v2
  branch v8, b1(v6), b3
b3:
  return []
}"#,
        r#"// 0x1300 sub_1300
void sub_1300(uint64_t r1)
{
    while (*(uint64_u *)r1 != 0) {
        *(uint64_u *)r1 = r1;
        r1 = r1 + 16;
    }
    return;
}
"#,
    );
}

/// A returned parameter assigned right before each copy of its return: `return 7;`, not
/// `v1 = 7; return v1;`.
#[test]
fn returned_copies_take_their_value() {
    check(
        r#"func @0x1400 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 0
  v2:1 = eq v0, v1
  v3:64 = const 7
  v4:64 = const 8
  v5:64 = const 9
  branch v2, b1, b5
b1:
  store v0, v0
  v6:1 = ult v0, v3
  branch v6, b3(v3), b2
b2:
  store v0, v1
  jump b4
b5:
  store v0, v3
  v7:1 = ult v0, v4
  branch v7, b3(v4), b6
b6:
  store v0, v4
  jump b4
b4:
  v8:1 = ult v0, v5
  branch v8, b3(v5), b7
b7:
  store v0, v5
  return [r0=v0]
b3(v9:64):
  return [r0=v9]
}"#,
        r#"// 0x1400 sub_1400
uint64_t sub_1400(uint64_t r1)
{
    if (r1 == 0) {
        *(uint64_u *)r1 = r1;
        if (r1 < 7) {
            return /*r0*/ 7;
        }
        *(uint64_u *)r1 = 0;
    } else {
        *(uint64_u *)r1 = 7;
        if (r1 < 8) {
            return /*r0*/ 8;
        }
        *(uint64_u *)r1 = 8;
    }
    if (r1 < 9) {
        return /*r0*/ 9;
    }
    *(uint64_u *)r1 = 9;
    return /*r0*/ r1;
}
"#,
    );
}

/// A variable holding objects of sibling classes (a factory's result register, joined at the
/// exit) is declared with their common base, or `void *` when the classes have none: never
/// with the class of the first object (CLASSES.md section 14a).
#[test]
fn a_variable_of_sibling_classes_is_their_base() {
    let ir = r#"func @0x1300 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = const 1
  v2:1 = eq v0, v1
  v3:64 = const 0x401000
  branch v2, b1, b2
b1:
  v4 = call v3 direct=0x401000 [r1=v0] -> {r0}
  v5:64 = calldef v4, r0
  store v5, v1
  jump b3(v5)
b2:
  v6 = call v3 direct=0x401000 [r1=v0] -> {r0}
  v7:64 = calldef v6, r0
  store v7, v0
  jump b3(v7)
b3(v8:64):
  return [r0=v8]
}"#;
    let structs =
        ["Rect", "Circle", "Shape"].map(|name| StructFact { name, pointer: None, fields: &[], vptrs: &[] });
    let object = |value| ValueFact {
        value: Inst::from_u32(value),
        ty: Some(TypeHint::Ptr { pointee: Some(if value == 6 { 0 } else { 1 }) }),
        name: None,
        likely: true,
    };
    // (The stores have ids of their own: the results are instructions 6 and 10.)
    let values = [object(6), object(10)];
    let facts = Facts {
        result: Some(ResultFact { regs: &[R0], ty: None, bits: 0, likely: false }),
        values: &values,
        structs: &structs,
        class_structs: &[0, 1, 2],
        class_joins: &[(0, 1, 2)],
        ..Facts::default()
    };
    let text = support::emit_with(ir, &facts, &fd_emit::NoNames, EmitOptions::default());
    assert!(text.contains("struct Shape *v1;") && !text.contains("struct Rect *"), "{text}");
    // Unrelated classes: no class (an untyped value).
    let unrelated = Facts { class_joins: &[], ..facts };
    let text = support::emit_with(ir, &unrelated, &fd_emit::NoNames, EmitOptions::default());
    assert!(!text.contains("struct "), "{text}");
    // Structures that are no classes keep the first one's name, as before.
    let plain = Facts { class_structs: &[], class_joins: &[], ..facts };
    let text = support::emit_with(ir, &plain, &fd_emit::NoNames, EmitOptions::default());
    assert!(text.contains("struct Circle *v1;") || text.contains("struct Rect *v1;"), "{text}");
}

/// Imported register/constant definitions (`Names::constant_comment`) annotate non-trivial
/// integer literals inline (`0x10200c /* NV_PMC_BOOT_0 */`), including collisions capped cleanly
/// (`/* A | B */`) and switch cases, while remaining silent in `raw` mode and leaving AST checks
/// unaffected.
#[test]
fn constant_comments_annotate_registers_and_switch_cases() {
    struct RegNames;
    impl Names for RegNames {
        fn constant_comment(&self, value: u64) -> Option<&str> {
            match value {
                0x10200c => Some("NV_PMC_BOOT_0"),
                0x88040 => Some("NV_PBUS_PCI_NV_0 | NV_PBUS_ID"),
                0xc020_462a => Some("NV_ESC_RM_ALLOC"),
                _ => None,
            }
        }
    }
    let ir = r#"func @0x1400 isa=test form=ssa {
b0:
  v0:64 = entryreg r1
  v1:64 = entryreg r2
  v2:64 = const 0x10200c
  v3:64 = add v0, v2
  v4:32 = load v3
  v5:32 = const 0x88040
  v6:32 = or v4, v5
  v7:32 = trunc v1
  switch v7, 0xc020462a => b1, 1 => b2, default => b3
b1:
  v8:32 = const 1
  v9:32 = add v6, v8
  jump b4(v9)
b2:
  v10:32 = const 2
  v11:32 = add v6, v10
  jump b4(v11)
b3:
  jump b4(v6)
b4(v12:32):
  v13:64 = zext v12
  return [r0=v13]
}"#;
    let text = support::emit_with(ir, &Facts::default(), &RegNames, EmitOptions::default());
    assert!(text.contains("0x10200c /* NV_PMC_BOOT_0 */"), "{text}");
    assert!(text.contains("0x88040 /* NV_PBUS_PCI_NV_0 | NV_PBUS_ID */"), "{text}");
    assert!(text.contains("case 0xc020462a /* NV_ESC_RM_ALLOC */:"), "{text}");
    // Small constants without defs are never spammed.
    assert!(text.contains("case 1:"), "{text}");
    assert!(!text.contains("case 1 /*"), "{text}");

    // Raw mode suppresses presentation comments.
    let raw = support::emit_with(
        ir,
        &Facts::default(),
        &RegNames,
        EmitOptions { raw: true, ..EmitOptions::default() },
    );
    assert!(!raw.contains("NV_PMC_BOOT_0"), "{raw}");
}
