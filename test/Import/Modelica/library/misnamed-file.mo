// RUN: not marco -emit-mlir-bmodelica --model=M --modelica-path=%S/Inputs/first -o - %s 2>&1 | FileCheck %s

// COM: The file is found, but it defines a class with another name.

// CHECK: Misnamed.mo:{{.*}}: warning: the class 'Misnamed' is not defined by its file
// CHECK: misnamed-file.mo:[[@LINE+3]]:{{.*}}: error: unknown class 'Lib.Misnamed'

model M
    Lib.Misnamed x;
end M;
