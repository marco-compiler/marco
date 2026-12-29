// RUN: marco -emit-mlir-modelica --model=M --modelica-path=%S/Inputs/first -o - %s | FileCheck %s

// COM: The classes that are not needed are omitted.

// CHECK-NOT: invalid
// CHECK-NOT: Unused
// CHECK-DAG: @pi
// CHECK-DAG: @asin
// CHECK-DAG: @M
// CHECK-NOT: invalid
// CHECK-NOT: Nested

model M
    Real x = Lib.Constants.pi;
end M;
