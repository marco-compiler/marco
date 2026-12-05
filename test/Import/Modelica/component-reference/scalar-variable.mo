// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : !modelica.real
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.real
// CHECK-NEXT:      modelica.assignment_sides %[[y]] = %[[x]]

function Foo
    input Real x;
    output Real y;
algorithm
    y := x;
end Foo;
