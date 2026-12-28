// RUN: marco -emit-mlir-bmodelica --model=Lib.Nested.Second --modelica-path=%S/Inputs/first -o - %s | FileCheck %s

// COM: The model may belong to a library.

// CHECK: bmodelica.model @Lib.Nested.Second

package P
end P;
