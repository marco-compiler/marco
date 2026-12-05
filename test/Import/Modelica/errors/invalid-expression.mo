// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/operands.mo 2>&1 | FileCheck %s --check-prefix=OPERANDS
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/scalar.mo 2>&1 | FileCheck %s --check-prefix=SCALAR
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/subscripts.mo 2>&1 | FileCheck %s --check-prefix=SUBSCRIPTS
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/shape.mo 2>&1 | FileCheck %s --check-prefix=SHAPE
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/argument.mo 2>&1 | FileCheck %s --check-prefix=ARGUMENT
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/derived.mo 2>&1 | FileCheck %s --check-prefix=DERIVED

// OPERANDS: error: {{.*}}operands have incompatible shapes: 'tensor<3x!modelica.real>' and 'tensor<2x!modelica.real>'
// SCALAR: error: {{.*}}subscripts applied to a scalar value
// SUBSCRIPTS: error: {{.*}}too many subscripts for an array of rank 1
// SHAPE: error: {{.*}}array elements must have the same shape
// ARGUMENT: error: {{.*}}operand must be an array of simple type, but got '!modelica.real'
// DERIVED: error: {{.*}}the derivative definition of 'd' is cyclic

//--- operands.mo
model M
    Real x; Real[3] v; Real[2] w;
equation
    x = v + w;
end M;

//--- scalar.mo
model M
    Real x; Real y;
equation
    x = y[1];
end M;

//--- subscripts.mo
model M
    Real x; Real[3] v;
equation
    x = v[1, 2];
end M;

//--- shape.mo
model M
    Real[2,2] x;
equation
    x = {{1, 2}, {3}};
end M;

//--- argument.mo
model M
    Real x;
equation
    x = sum(1.0);
end M;

//--- derived.mo
function d = der(h, a);

function h = der(d, a);

model M
    Real x;
equation
    x = d(1.0);
end M;
