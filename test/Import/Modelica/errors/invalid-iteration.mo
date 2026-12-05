// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/step.mo 2>&1 | FileCheck %s --check-prefix=STEP
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/reduction.mo 2>&1 | FileCheck %s --check-prefix=REDUCTION

// STEP: error: {{.*}}the step of a range can't be zero
// REDUCTION: error: {{.*}}the range of an iterator must be a vector

//--- step.mo
model M
    Real[3] v;
equation
    for i in 1:0:3 loop v[i] = 1; end for;
end M;

//--- reduction.mo
model M
    Real x;
equation
    x = sum(i for i in 3);
end M;
