// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : !modelica.object<@R>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[r]], @x : (!modelica.object<@R>) -> !modelica.real
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.real
// CHECK-NEXT:      modelica.assignment_sides %[[member]] = %[[x]]

record R
    Real x;
end R;

function Foo
    input Real x;
    output R r;
algorithm
    r.x := x;
end Foo;
