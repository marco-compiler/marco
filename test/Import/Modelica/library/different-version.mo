// RUN: marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s 2>&1 | FileCheck %s

// CHECK: different-version.mo:[[@LINE+7]]:{{.*}}: warning: the version 3.0.0 of the library 'Lib' is required, but the version 1.0.0 is used
// CHECK: bmodelica.model @M

model M
    Real x;
equation
    x = Lib.Constants.pi;
    annotation(uses(Lib(version = "3.0.0")));
end M;
