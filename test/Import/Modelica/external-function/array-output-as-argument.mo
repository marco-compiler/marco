// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @arrayOutputAsArgument
// CHECK:       modelica.external "C" "foo" {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<2x!modelica.int>
// CHECK-NEXT:      modelica.yield %[[x]]
// CHECK-NEXT:  }

function arrayOutputAsArgument
    output Integer[2] x;
external "C" foo(x);
end arrayOutputAsArgument;
