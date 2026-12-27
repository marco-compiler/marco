// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-linalg | FileCheck %s

// CHECK-LABEL: @staticTensors
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x4xi64>) -> tensor<4x3xi64>
// CHECK:   %[[destination:.*]] = tensor.empty()
// CHECK:   %[[result:.*]] = linalg.transpose ins(%[[arg0]] : tensor<3x4xi64>) outs(%[[destination]] : tensor<4x3xi64>) permutation = [1, 0]
// CHECK:   return %[[result]]

func.func @staticTensors(%arg0 : tensor<3x4xi64>) -> tensor<4x3xi64> {
    %0 = bmodelica.transpose %arg0 : tensor<3x4xi64> -> tensor<4x3xi64>
    func.return %0 : tensor<4x3xi64>
}

// -----

// CHECK-LABEL: @dynamicTensors
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x?xi64>) -> tensor<?x3xi64>
// CHECK:   %[[one:.*]] = arith.constant 1 : index
// CHECK:   %[[dim:.*]] = tensor.dim %[[arg0]], %[[one]]
// CHECK:   %[[destination:.*]] = tensor.empty(%[[dim]])
// CHECK:   %[[result:.*]] = linalg.transpose
// CHECK:   return %[[result]]

func.func @dynamicTensors(%arg0 : tensor<3x?xi64>) -> tensor<?x3xi64> {
    %0 = bmodelica.transpose %arg0 : tensor<3x?xi64> -> tensor<?x3xi64>
    func.return %0 : tensor<?x3xi64>
}

// -----

// CHECK-LABEL: @baseModelicaTypes
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x4x!bmodelica.real>) -> tensor<4x3x!bmodelica.real>
// CHECK:   %[[arg0_casted:.*]] = builtin.unrealized_conversion_cast %[[arg0]] : tensor<3x4x!bmodelica.real> to tensor<3x4xf64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<4x3xf64>
// CHECK:   %[[result:.*]] = linalg.transpose ins(%[[arg0_casted]] : tensor<3x4xf64>) outs(%[[destination]] : tensor<4x3xf64>) permutation = [1, 0]
// CHECK:   %[[result_casted:.*]] = builtin.unrealized_conversion_cast %[[result]] : tensor<4x3xf64> to tensor<4x3x!bmodelica.real>
// CHECK:   return %[[result_casted]]

func.func @baseModelicaTypes(%arg0 : tensor<3x4x!bmodelica.real>) -> tensor<4x3x!bmodelica.real> {
    %0 = bmodelica.transpose %arg0 : tensor<3x4x!bmodelica.real> -> tensor<4x3x!bmodelica.real>
    func.return %0 : tensor<4x3x!bmodelica.real>
}

// -----

// CHECK-LABEL: @integerTensorRealResult
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x4xi64>) -> tensor<4x3xf64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<4x3xi64>
// CHECK:   %[[transposed:.*]] = linalg.transpose ins(%[[arg0]] : tensor<3x4xi64>) outs(%[[destination]] : tensor<4x3xi64>) permutation = [1, 0]
// CHECK:   %[[result:.*]] = linalg.generic {{.*}} ins(%[[transposed]] : tensor<4x3xi64>) outs(%{{.*}} : tensor<4x3xf64>)
// CHECK:       bmodelica.cast %{{.*}} : i64 -> f64
// CHECK:   return %[[result]]

func.func @integerTensorRealResult(%arg0 : tensor<3x4xi64>) -> tensor<4x3xf64> {
    %0 = bmodelica.transpose %arg0 : tensor<3x4xi64> -> tensor<4x3xf64>
    func.return %0 : tensor<4x3xf64>
}
