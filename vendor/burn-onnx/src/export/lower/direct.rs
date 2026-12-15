//! Lowering for operations that map directly to one ONNX node.
//!
//! Input and output ordering is taken directly from [`burn::backend::ir::OperationIr`].

use burn::backend::ir::{
    ActivationOperationIr, BoolOperationIr, CastOpIr, DimOpIr, FloatOperationIr, IntOperationIr,
    OperationIr, ScalarIr, UnaryOpIr,
};

use crate::export::ExportError;

use super::context::LoweringContext;

/// Lower operations whose ONNX form has the same tensor inputs and outputs.
pub(super) fn lower(
    context: &mut LoweringContext<'_>,
    index: usize,
    operation: &OperationIr,
) -> Result<bool, ExportError> {
    if let Some(cast) = cast_operation(operation) {
        lower_cast(context, index, cast)?;
        return Ok(true);
    }
    if let OperationIr::Activation(operation) = operation {
        match operation {
            ActivationOperationIr::Softmax(softmax) => {
                lower_axis_op(context, index, "Softmax", softmax);
                return Ok(true);
            }
            ActivationOperationIr::LogSoftmax(softmax) => {
                lower_axis_op(context, index, "LogSoftmax", softmax);
                return Ok(true);
            }
            ActivationOperationIr::Gelu(gelu) => {
                lower_gelu(context, index, gelu);
                return Ok(true);
            }
            _ => {}
        }
    }
    let op_type = match operation {
        OperationIr::Float(_, operation) => match operation {
            FloatOperationIr::Exp(_) => "Exp",
            FloatOperationIr::Log(_) => "Log",
            FloatOperationIr::Sqrt(_) => "Sqrt",
            FloatOperationIr::Tanh(_) => "Tanh",
            FloatOperationIr::Cos(_) => "Cos",
            FloatOperationIr::Sin(_) => "Sin",
            FloatOperationIr::Erf(_) => "Erf",
            FloatOperationIr::Matmul(_) => "MatMul",
            _ => return Ok(false),
        },
        OperationIr::Int(IntOperationIr::Matmul(_)) => "MatMul",
        OperationIr::Activation(operation) => match operation {
            ActivationOperationIr::Relu(_) => "Relu",
            ActivationOperationIr::Sigmoid(_) => "Sigmoid",
            _ => return Ok(false),
        },
        _ => return Ok(false),
    };
    let inputs = operation
        .inputs()
        .map(|tensor| context.tensor_name(tensor.id))
        .collect();
    let outputs = operation
        .outputs()
        .map(|tensor| context.tensor_name(tensor.id))
        .collect();
    context.node(format!("node_{index}"), op_type, inputs, outputs);
    Ok(true)
}

fn cast_operation(operation: &OperationIr) -> Option<&CastOpIr> {
    match operation {
        OperationIr::Int(IntOperationIr::IntoFloat(cast))
        | OperationIr::Bool(BoolOperationIr::IntoFloat(cast))
        | OperationIr::Bool(BoolOperationIr::IntoInt(cast)) => Some(cast),
        OperationIr::Float(_, FloatOperationIr::IntoInt(cast)) => Some(cast),
        _ => None,
    }
}

fn lower_cast(
    context: &mut LoweringContext<'_>,
    index: usize,
    cast: &CastOpIr,
) -> Result<(), ExportError> {
    let input = context.tensor_name(cast.input.id);
    let output = context.tensor_name(cast.out.id);
    let to = super::onnx_dtype_parts(cast.out.id, cast.out.dtype)?;
    context.node(format!("node_{index}"), "Cast", vec![input], vec![output]);
    context.int_attribute("to", to as i64);
    Ok(())
}

/// Lower a softmax-family reduction, whose only extra information is the axis.
fn lower_axis_op(
    context: &mut LoweringContext<'_>,
    index: usize,
    op_type: &'static str,
    operation: &DimOpIr,
) {
    let input = context.tensor_name(operation.input.id);
    let output = context.tensor_name(operation.out.id);
    context.node(format!("node_{index}"), op_type, vec![input], vec![output]);
    context.int_attribute("axis", operation.axis as i64);
}

/// Lower GELU as `0.5 * x * (1 + erf(x / sqrt(2)))`; ONNX only has Gelu from opset 20.
fn lower_gelu(context: &mut LoweringContext<'_>, index: usize, operation: &UnaryOpIr) {
    let dtype = operation.input.dtype;
    let x = context.tensor_name(operation.input.id);
    let output = context.tensor_name(operation.out.id);

    let constants = [
        ("sqrt2", ScalarIr::new(core::f64::consts::SQRT_2, &dtype)),
        ("half", ScalarIr::new(0.5f32, &dtype)),
        ("one", ScalarIr::new(1.0f32, &dtype)),
    ];
    let mut names = Vec::with_capacity(constants.len());
    for (suffix, value) in constants {
        let name = format!("node_{index}_{suffix}");
        context.scalar_initializer(name.clone(), dtype, value, operation.input.id).ok();
        names.push(name);
    }
    let [sqrt2, half, one] = [names[0].clone(), names[1].clone(), names[2].clone()];

    let scaled = format!("node_{index}_scaled");
    context.node(scaled.clone(), "Div", vec![x.clone(), sqrt2], vec![scaled.clone()]);
    let erf = format!("node_{index}_erf");
    context.node(erf.clone(), "Erf", vec![scaled], vec![erf.clone()]);
    let shifted = format!("node_{index}_shifted");
    context.node(shifted.clone(), "Add", vec![erf, one], vec![shifted.clone()]);
    let damped = format!("node_{index}_damped");
    context.node(damped.clone(), "Mul", vec![x, half], vec![damped.clone()]);
    context.node(format!("node_{index}"), "Mul", vec![damped, shifted], vec![output]);
}
