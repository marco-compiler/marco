// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : tensor<3x4x!modelica.real>
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<2x3x4x!modelica.real>
// CHECK-NEXT:      %[[index:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:      %[[view:.*]] = modelica.subscript %[[x]][%[[index]]] : (tensor<2x3x4x!modelica.real>, !modelica.int) -> tensor<3x4x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[y]] = %[[view]]

function Foo
    input Real[2,3,4] x;
    output Real[3,4] y;
algorithm
    y := x[1];
end Foo;
