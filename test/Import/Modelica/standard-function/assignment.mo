// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @variableCopy
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : tensor<3x!modelica.int>
// CHECK-NEXT:      %[[index:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:      %[[element:.*]] = modelica.subscript %[[y]][%[[index]]] : (tensor<3x!modelica.int>, !modelica.int) -> !modelica.int
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      modelica.assignment_sides %[[element]] = %[[x]]

// CHECK-LABEL: modelica.function @arrayCopy
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : tensor<?x!modelica.int>
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<?x!modelica.int>
// CHECK-NEXT:      modelica.assignment_sides %[[y]] = %[[x]]

// CHECK-LABEL: modelica.function @constantOutput
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      %[[value:.*]] = modelica.constant #modelica<int 10>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[value]]

// COM: The conversion of the Integer value is left to the later stages.

// CHECK-LABEL: modelica.function @implicitCastIntegerToReal
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : !modelica.real
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      modelica.assignment_sides %[[y]] = %[[x]] : !modelica.real = !modelica.int

function variableCopy
    input Integer x;
    output Integer[3] y;
algorithm
    y[1] := x;
end variableCopy;



function arrayCopy
    input Integer[:] x;
    output Integer[:] y;
algorithm
    y := x;
end arrayCopy;



function constantOutput
    output Integer x;
algorithm
    x := 10;
end constantOutput;



function implicitCastIntegerToReal
    input Integer x;
    output Real y;
algorithm
    y := x;
end implicitCastIntegerToReal;
