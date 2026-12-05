// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @arrayResult
// CHECK:       modelica.external "C" "foo" output {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : tensor<10x!modelica.int>
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      modelica.yield %[[y]], %[[x]]
// CHECK-NEXT:  }

function arrayResult
    input Integer x;
    output Integer[10] y;
external "C" y = foo(x);
end arrayResult;
