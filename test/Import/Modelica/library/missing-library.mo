// RUN: not marco -emit-mlir-bmodelica --model=M -o - %s 2>&1 | FileCheck %s

// CHECK: warning: can't find the library 'Lib 1.0.0' in the directories given by '--modelica-path'
// CHECK: error: unknown name 'Lib'

model M
    Real x;
equation
    x = Lib.Constants.pi;
    annotation(uses(Lib(version = "1.0.0")));
end M;
