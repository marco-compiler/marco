// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @foo
// CHECK-NEXT:  modelica.component input @x : @Integer -> tensor<?x!modelica.int> dims [:]
// CHECK-NEXT:  modelica.component output @y : @Integer -> !modelica.int
// CHECK-NEXT:  modelica.component protected @z : @Integer -> tensor<2x!modelica.int> dims [2]

function foo
    input Integer[:] x;
    output Integer y;
protected
    Integer[2] z;
algorithm
end foo;
