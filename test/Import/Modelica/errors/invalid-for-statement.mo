// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/zero.mo 2>&1 | FileCheck %s --check-prefix=ZERO

// ZERO: error: {{.*}}the step of a range can't be zero

//--- zero.mo
model M
    Real x;
algorithm
    for i in 1:0:3 loop x := i; end for;
end M;
