// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first --modelica-path=%S/Inputs/second -o - %s 2>&1 | FileCheck %s

// COM: The required versions are preferred, regardless of the order of the
// COM: directories. The build information is ignored.

// CHECK-NOT: warning
// CHECK-DAG: real 2.000000e+01
// CHECK-DAG: real 1.000000e+02

model M
    Real x;
    Real y;
equation
    x = Lib.c;
    y = Other.c;
    annotation(uses(Lib(version = "2.0.0"), Other(version = "1.0.0")));
end M;
