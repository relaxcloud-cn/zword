//! Carry arithmetic, shifts, rotates, and double shifts for 32-bit x86.

use iced_x86::Mnemonic;

use super::super::x86_core::carry_arithmetic;
use super::{
    BinaryOp, Effect, FlagRule, Location, Operands, Value, arithmetic_effects32, location_bits,
    read,
};

pub(super) fn lift(operands: Operands<'_>, extended: bool) -> Option<Vec<Effect>> {
    match operands.instruction.mnemonic() {
        Mnemonic::Adc => lift_with_carry(operands, BinaryOp::Add, FlagRule::X86AddCarry),
        Mnemonic::Sbb => lift_with_carry(operands, BinaryOp::Subtract, FlagRule::X86SubtractBorrow),
        Mnemonic::Shl | Mnemonic::Sal => lift_shift(operands, BinaryOp::X86ShiftLeft),
        Mnemonic::Shr => lift_shift(operands, BinaryOp::X86ShiftRight),
        Mnemonic::Sar => lift_shift(operands, BinaryOp::X86ShiftArithmeticRight),
        Mnemonic::Rol if extended => lift_rotate(operands, BinaryOp::RotateLeft),
        Mnemonic::Ror if extended => lift_rotate(operands, BinaryOp::RotateRight),
        Mnemonic::Rcl if extended => lift_rotate_carry(operands, true),
        Mnemonic::Rcr if extended => lift_rotate_carry(operands, false),
        Mnemonic::Shld if extended => lift_double_shift(operands, true),
        Mnemonic::Shrd if extended => lift_double_shift(operands, false),
        _ => None,
    }
}

fn lift_with_carry(operands: Operands<'_>, op: BinaryOp, rule: FlagRule) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let right = operands.value(1, location_bits(&destination))?;
    Some(carry_arithmetic(destination, right, op, rule))
}

fn shift_count(
    operands: Operands<'_>,
    operand: u32,
    destination: &Location,
) -> Option<(Value, Option<u64>)> {
    let count = operands.value(operand, 8)?;
    let constant_count = match &count {
        Value::Constant { value, .. } => Some(value & 31),
        _ => None,
    };
    // The IR cannot express a memory write conditional on the masked count.
    if matches!(destination, Location::Memory { .. })
        && constant_count.is_none_or(|count| count == 0)
    {
        return None;
    }
    Some((count, constant_count))
}

fn lift_shift(operands: Operands<'_>, op: BinaryOp) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let (count, constant_count) = shift_count(operands, 1, &destination)?;
    if constant_count == Some(0) {
        return Some(vec![Effect::Nop]);
    }
    let value = read(destination.clone());
    Some(arithmetic_effects32(
        destination,
        op,
        value,
        count,
        Some(FlagRule::X86Shift),
    ))
}

fn lift_rotate(operands: Operands<'_>, op: BinaryOp) -> Option<Vec<Effect>> {
    if operands.instruction.op_count() != 2 {
        return None;
    }
    let destination = operands.location(0)?;
    let (count, constant_count) = shift_count(operands, 1, &destination)?;
    if constant_count == Some(0) {
        return Some(vec![Effect::Nop]);
    }
    let value = read(destination.clone());
    Some(arithmetic_effects32(
        destination,
        op,
        value,
        count,
        Some(FlagRule::X86Rotate),
    ))
}

fn lift_rotate_carry(operands: Operands<'_>, left: bool) -> Option<Vec<Effect>> {
    if operands.instruction.op_count() != 2 {
        return None;
    }
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let (count, _) = shift_count(operands, 1, &destination)?;
    Some(vec![Effect::X86RotateCarry {
        destination,
        count,
        left,
        bits,
    }])
}

fn lift_double_shift(operands: Operands<'_>, left: bool) -> Option<Vec<Effect>> {
    if operands.instruction.op_count() != 3 {
        return None;
    }
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    if !matches!(bits, 16 | 32) {
        return None;
    }
    let source = operands.value(1, bits)?;
    let (count, _) = shift_count(operands, 2, &destination)?;
    Some(vec![Effect::X86DoubleShift {
        destination,
        source,
        count: Box::new(count),
        left,
        bits,
    }])
}

#[cfg(test)]
mod tests {
    use iced_x86::{Decoder, DecoderOptions};

    use super::super::super::SelectCondition;
    use super::super::binary;
    use super::*;

    fn effects(bytes: &[u8]) -> Option<Vec<Effect>> {
        lift(
            Operands {
                instruction: &Decoder::new(32, bytes, DecoderOptions::NONE).decode(),
                model_segments: false,
            },
            true,
        )
    }

    #[test]
    fn carry_uses_original_operands_and_matching_widths() {
        for (bytes, op, rule, bits, immediate) in [
            (
                &[0x80, 0xd4, 0xff][..],
                BinaryOp::Add,
                FlagRule::X86AddCarry,
                8,
                0xff,
            ),
            (
                &[0x66, 0x83, 0xd8, 0xff][..],
                BinaryOp::Subtract,
                FlagRule::X86SubtractBorrow,
                16,
                0xffff,
            ),
        ] {
            let effects = effects(bytes).unwrap();
            let [
                Effect::Write {
                    value:
                        Value::Binary {
                            op: result_op,
                            left: result,
                            right: carry,
                            bits: result_bits,
                        },
                    ..
                },
                Effect::Flags {
                    op: actual_op,
                    rule: actual_rule,
                    left,
                    right,
                    bits: flag_bits,
                },
            ] = effects.as_slice()
            else {
                panic!("unexpected effects: {effects:?}");
            };
            assert_eq!((*actual_op, *actual_rule, *flag_bits), (op, rule, bits));
            assert_eq!((*result_op, *result_bits), (op, bits));
            assert_eq!(
                *result.as_ref(),
                binary(op, left.clone(), right.clone(), bits)
            );
            assert_eq!(
                *right,
                Value::Constant {
                    value: immediate,
                    bits,
                }
            );
            assert!(matches!(
                carry.as_ref(),
                Value::Select {
                    condition: SelectCondition::X86 { code },
                    when_true,
                    when_false,
                    bits: carry_bits,
                } if code == "b" && *carry_bits == bits
                    && **when_true == (Value::Constant { value: 1, bits })
                    && **when_false == (Value::Constant { value: 0, bits })
            ));
        }
    }

    #[test]
    fn legacy_shifts_use_five_count_bits_and_track_old_flags() {
        let zero_count = effects(&[0xc0, 0xe0, 32]).unwrap();
        assert_eq!(zero_count, vec![Effect::Nop]);
        assert!(effects(&[0xc0, 0x20, 32]).is_none()); // shl byte ptr [eax], 32
        assert!(effects(&[0xd3, 0x20]).is_none()); // shl [eax], cl
        for (bytes, expected_op, expected_bits) in [
            (&[0xd1, 0xe0][..], BinaryOp::X86ShiftLeft, 32),
            (&[0xc0, 0xe8, 8][..], BinaryOp::X86ShiftRight, 8),
            (
                &[0x66, 0xd3, 0xf9][..],
                BinaryOp::X86ShiftArithmeticRight,
                16,
            ),
            (&[0xd1, 0x28][..], BinaryOp::X86ShiftRight, 32),
        ] {
            let effects = effects(bytes).unwrap();
            assert!(matches!(
                effects.as_slice(),
                [
                    Effect::Write { value: Value::Binary { op: value_op, .. }, .. },
                    Effect::Flags { op, rule: FlagRule::X86Shift, bits, .. },
                ] if *value_op == expected_op && *op == expected_op && *bits == expected_bits
            ));
        }
    }

    #[test]
    fn rotates_and_double_shifts_use_five_count_bits() {
        assert_eq!(effects(&[0xc0, 0xc0, 32]).unwrap(), vec![Effect::Nop]); // rol al, 32
        assert!(effects(&[0xc0, 0x00, 32]).is_none()); // rol byte ptr [eax], 32
        assert!(effects(&[0xd3, 0x00]).is_none()); // rol [eax], cl
        for (bytes, expected_op, expected_bits) in [
            (&[0xc0, 0xc0, 3][..], BinaryOp::RotateLeft, 8), // rol al, 3
            (&[0xc1, 0xc8, 13][..], BinaryOp::RotateRight, 32), // ror eax, 13
            (&[0x66, 0xd3, 0xc1][..], BinaryOp::RotateLeft, 16), // rol cx, cl
            (&[0xd1, 0x08][..], BinaryOp::RotateRight, 32),  // ror dword ptr [eax], 1
        ] {
            let effects = effects(bytes).unwrap();
            assert!(matches!(
                effects.as_slice(),
                [
                    Effect::Write { value: Value::Binary { op: value_op, .. }, .. },
                    Effect::Flags { op, rule: FlagRule::X86Rotate, bits, .. },
                ] if *value_op == expected_op && *op == expected_op && *bits == expected_bits
            ));
        }

        for (bytes, expected_left, expected_bits) in [
            (&[0xd0, 0xd0][..], true, 8),        // rcl al, 1
            (&[0xc1, 0xd8, 5][..], false, 32),   // rcr eax, 5
            (&[0x66, 0xd3, 0xd2][..], true, 16), // rcl dx, cl
        ] {
            let effects = effects(bytes).unwrap();
            assert!(matches!(
                effects.as_slice(),
                [Effect::X86RotateCarry { left, bits, .. }]
                    if *left == expected_left && *bits == expected_bits
            ));
        }
        assert!(effects(&[0xd3, 0x10]).is_none()); // rcl dword ptr [eax], cl

        for (bytes, expected_left, expected_bits) in [
            (&[0x0f, 0xa4, 0xd0, 4][..], true, 32), // shld eax, edx, 4
            (&[0x0f, 0xad, 0xd0][..], false, 32),   // shrd eax, edx, cl
            (&[0x66, 0x0f, 0xac, 0xd0, 3][..], false, 16), // shrd ax, dx, 3
        ] {
            let effects = effects(bytes).unwrap();
            assert!(matches!(
                effects.as_slice(),
                [Effect::X86DoubleShift { left, bits, .. }]
                    if *left == expected_left && *bits == expected_bits
            ));
        }
        assert!(effects(&[0x0f, 0xa5, 0x10]).is_none()); // shld [eax], edx, cl
    }
}
