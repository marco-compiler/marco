// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/inline.mo 2>&1 | FileCheck %s --check-prefix=INLINE
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/order.mo 2>&1 | FileCheck %s --check-prefix=ORDER
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/inverse.mo 2>&1 | FileCheck %s --check-prefix=INVERSE

// INLINE: error: {{.*}}the 'Inline' annotation must be a Boolean literal
// ORDER: error: {{.*}}the order of a derivative must be a positive Integer literal
// INVERSE: error: {{.*}}the arguments of an inverse must be inputs or outputs of the function

//--- inline.mo
function f
    input Real a;
    output Real b;
algorithm
    b := a;
    annotation(Inline = 1.5);
end f;

model M
    Real x;
end M;

//--- order.mo
function f
    input Real a;
    output Real b;
algorithm
    b := a;
    annotation(derivative(order = 0) = f);
end f;

model M
    Real x;
end M;

//--- inverse.mo
function f
    input Real a;
    output Real b;
algorithm
    b := a;
    annotation(inverse(a = f(z)));
end f;

model M
    Real x;
end M;
