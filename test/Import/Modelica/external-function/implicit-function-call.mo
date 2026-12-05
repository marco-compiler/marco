// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// COM: Without an explicit call, the default one is used.

// CHECK-LABEL: modelica.function @implicitCall
// CHECK:       modelica.external "C"{{$}}

function implicitCall
    input Integer x;
    output Integer y;
external "C";
end implicitCall;
