// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @warning
// CHECK:       modelica.assert {
// CHECK-NEXT:      %[[condition:.*]] = modelica.constant #modelica<bool false>
// CHECK-NEXT:      %[[message:.*]] = modelica.constant #modelica<string "message">
// CHECK-NEXT:      %[[level:.*]] = modelica.constant #modelica<enum "warning" = 2>
// CHECK-NEXT:      modelica.yield %[[condition]], %[[message]], %[[level]]

function warning
algorithm
    assert(false, "message", AssertionLevel.warning);
end warning;

// CHECK-LABEL: modelica.function @error
// CHECK:       modelica.assert {
// CHECK-NEXT:      %[[condition:.*]] = modelica.constant #modelica<bool false>
// CHECK-NEXT:      %[[message:.*]] = modelica.constant #modelica<string "message">
// CHECK-NEXT:      %[[level:.*]] = modelica.constant #modelica<enum "error" = 1>
// CHECK-NEXT:      modelica.yield %[[condition]], %[[message]], %[[level]]

function error
algorithm
    assert(false, "message", AssertionLevel.error);
end error;

// CHECK-LABEL: modelica.function @defaultLevel
// CHECK:       modelica.assert {
// CHECK-NEXT:      %[[condition:.*]] = modelica.constant #modelica<bool false>
// CHECK-NEXT:      %[[message:.*]] = modelica.constant #modelica<string "message">
// CHECK-NEXT:      modelica.yield %[[condition]], %[[message]]

function defaultLevel
algorithm
    assert(false, "message");
end defaultLevel;
