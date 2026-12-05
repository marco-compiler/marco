// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/number.mo 2>&1 | FileCheck %s --check-prefix=NUMBER
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/variable.mo 2>&1 | FileCheck %s --check-prefix=VARIABLE
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/class.mo 2>&1 | FileCheck %s --check-prefix=CLASS
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/type.mo 2>&1 | FileCheck %s --check-prefix=TYPE

// NUMBER: error: {{.*}}expected identifier, but found integer 1
// VARIABLE: error: {{.*}}duplicate declaration of 'x'
// CLASS: error: {{.*}}duplicate declaration of 'f'
// TYPE: error: {{.*}}functions can't be used as types

//--- number.mo
model M
    Real x;
    1 y;
end M;

//--- variable.mo
model M
    Real x; Integer x;
end M;

//--- class.mo
function f
    input Real a;
    output Real b;
algorithm
    b := a;
end f;

function f
    input Real a;
    output Real b;
algorithm
    b := a;
end f;

model M
    Real x;
end M;

//--- type.mo
function f
    input Real a;
    output Real b;
algorithm
    b := a;
end f;

model M
    f x;
end M;
