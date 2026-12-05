// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @arrayArgument
// CHECK:       modelica.external "C" "foo" output {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : !modelica.int
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<10x!modelica.int>
// CHECK-NEXT:      modelica.yield %[[y]], %[[x]]
// CHECK-NEXT:  }

function arrayArgument
    input Integer[10] x;
    output Integer y;
external "C" y = foo(x);
end arrayArgument;
