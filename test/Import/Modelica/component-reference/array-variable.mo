// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : tensor<2x!modelica.real>
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<2x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[y]] = %[[x]]

function Foo
    input Real[2] x;
    output Real[2] y;
algorithm
    y := x;
end Foo;
