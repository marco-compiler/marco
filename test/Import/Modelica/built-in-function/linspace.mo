// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK: %{{.*}} = modelica.linspace %{{.*}}, %{{.*}}, %{{.*}} : (!modelica.int, !modelica.int, !modelica.int) -> tensor<?x!modelica.real>

function foo
    input Integer start;
    input Integer stop;
    input Integer n;
    output Real[:] y;
algorithm
    y := linspace(start, stop, n);
end foo;
