// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-runtime-call | FileCheck %s

// CHECK: runtime.function private @_Msign_i64_i64(i64) -> i64

// CHECK-LABEL: @integerOperand
// CHECK-SAME: (%[[arg0:.*]]: i64) -> i64
// CHECK: %[[result:.*]] = runtime.call @_Msign_i64_i64(%[[arg0]])
// CHECK: return %[[result]]

func.func @integerOperand(%arg0: i64) -> i64 {
    %0 = bmodelica.sign %arg0 : i64 -> i64
    func.return %0 : i64
}

// -----

// CHECK: runtime.function private @_Msign_i64_i64(i64) -> i64

// CHECK-LABEL: @indexOperand
// CHECK-SAME: (%[[arg0:.*]]: index) -> index
// CHECK: %[[operand:.*]] = bmodelica.cast %[[arg0]] : index -> i64
// CHECK: %[[sign:.*]] = runtime.call @_Msign_i64_i64(%[[operand]])
// CHECK: %[[result:.*]] = bmodelica.cast %[[sign]] : i64 -> index
// CHECK: return %[[result]]

func.func @indexOperand(%arg0: index) -> index {
    %0 = bmodelica.sign %arg0 : index -> index
    func.return %0 : index
}

// -----

// CHECK: runtime.function private @_Msign_i64_f64(f64) -> i64

// CHECK-LABEL: @realOperand
// CHECK-SAME: (%[[arg0:.*]]: f64) -> f64
// CHECK: %[[sign:.*]] = runtime.call @_Msign_i64_f64(%[[arg0]])
// CHECK: %[[result:.*]] = bmodelica.cast %[[sign]] : i64 -> f64
// CHECK: return %[[result]]

func.func @realOperand(%arg0: f64) -> f64 {
    %0 = bmodelica.sign %arg0 : f64 -> f64
    func.return %0 : f64
}
