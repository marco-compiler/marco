// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:       func.func @getVariableSize(%[[vr:.*]]: i64) -> i64 {
// CHECK-NEXT:      %[[default:.*]] = arith.constant 0 : i64
// CHECK-NEXT:      cf.switch %[[vr]] : i64, [
// CHECK-DAG:           default: ^[[out:.*]](%[[default]] : i64),
// CHECK-DAG:           1: ^[[var0:.*]],
// CHECK-DAG:           2: ^[[var1:.*]],
// CHECK-DAG:           3: ^[[var2:.*]],
// CHECK-DAG:           4: ^[[var3:.*]],
// CHECK-DAG:           5: ^[[var4:.*]]
// CHECK-NEXT:  ]
// CHECK-NEXT:  ^[[var0]]:
// CHECK-NEXT:      %[[var_result:.*]] = arith.constant 1 : i64
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i64)
// CHECK-NEXT:  ^[[var1]]:
// CHECK-NEXT:      %[[var_result:.*]] = arith.constant 2 : i64
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i64)
// CHECK-NEXT:  ^[[var2]]:
// CHECK-NEXT:      %[[var_result:.*]] = arith.constant 2 : i64
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i64)
// CHECK-NEXT:  ^[[var3]]:
// CHECK-NEXT:      %[[var_result:.*]] = arith.constant 2 : i64
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i64)
// CHECK-NEXT:  ^[[var4]]:
// CHECK-NEXT:      %[[var_result:.*]] = arith.constant 4 : i64
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i64)
// CHECK-NEXT:  ^[[out]](%[[result:.*]]: i64):
// CHECK-NEXT:      return %[[result]] : i64
// CHECK-NEXT:  }

fmi3.variable_sizes [1, 2, 2, 2, 4]
