// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-linalg | FileCheck %s

// CHECK-LABEL: @scalarTensorProductInteger
// CHECK-SAME:  (%[[arg0:.*]]: i64, %[[arg1:.*]]: tensor<3x4xi64>) -> tensor<3x4xi64>
// CHECK:   %[[splat:.*]] = tensor.splat %[[arg0]] : tensor<3x4xi64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<3x4xi64>
// CHECK:   %[[result:.*]] = linalg.mul ins(%[[arg1]], %[[splat]] : tensor<3x4xi64>, tensor<3x4xi64>) outs(%[[destination]] : tensor<3x4xi64>) -> tensor<3x4xi64>
// CHECK:   return %[[result]]

func.func @scalarTensorProductInteger(%arg0 : i64, %arg1 : tensor<3x4xi64>) -> tensor<3x4xi64> {
    %0 = bmodelica.mul %arg0, %arg1 : i64, tensor<3x4xi64> -> tensor<3x4xi64>
    func.return %0 : tensor<3x4xi64>
}

// -----

// CHECK-LABEL: @tensorScalarProductInteger
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x4xi64>, %[[arg1:.*]]: i64) -> tensor<3x4xi64>
// CHECK:   %[[splat:.*]] = tensor.splat %[[arg1]] : tensor<3x4xi64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<3x4xi64>
// CHECK:   %[[result:.*]] = linalg.mul ins(%[[arg0]], %[[splat]] : tensor<3x4xi64>, tensor<3x4xi64>) outs(%[[destination]] : tensor<3x4xi64>) -> tensor<3x4xi64>
// CHECK:   return %[[result]]

func.func @tensorScalarProductInteger(%arg0 : tensor<3x4xi64>, %arg1 : i64) -> tensor<3x4xi64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3x4xi64>, i64 -> tensor<3x4xi64>
    func.return %0 : tensor<3x4xi64>
}

// -----

// CHECK-LABEL: @scalarTensorProductMixedTypes
// CHECK-SAME:  (%[[arg0:.*]]: i64, %[[arg1:.*]]: tensor<3xf64>) -> tensor<3xf64>
// CHECK:   %[[casted:.*]] = bmodelica.cast %[[arg0]] : i64 -> f64
// CHECK:   %[[splat:.*]] = tensor.splat %[[casted]] : tensor<3xf64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<3xf64>
// CHECK:   %[[result:.*]] = linalg.mul ins(%[[arg1]], %[[splat]] : tensor<3xf64>, tensor<3xf64>) outs(%[[destination]] : tensor<3xf64>) -> tensor<3xf64>
// CHECK:   return %[[result]]

func.func @scalarTensorProductMixedTypes(%arg0 : i64, %arg1 : tensor<3xf64>) -> tensor<3xf64> {
    %0 = bmodelica.mul %arg0, %arg1 : i64, tensor<3xf64> -> tensor<3xf64>
    func.return %0 : tensor<3xf64>
}

// -----

// CHECK-LABEL: @crossProductInteger
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3xi64>, %[[arg1:.*]]: tensor<3xi64>) -> i64
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<i64>
// CHECK:   %[[zero:.*]] = arith.constant 0 : i64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : i64) outs(%[[destination]] : tensor<i64>) -> tensor<i64>
// CHECK:   %[[tensor_result:.*]] = linalg.dot ins(%[[arg0]], %[[arg1]] : tensor<3xi64>, tensor<3xi64>) outs(%[[filled]] : tensor<i64>) -> tensor<i64>
// CHECK:   %[[result:.*]] = tensor.extract %[[tensor_result]][]
// CHECK:   return %[[result]]

func.func @crossProductInteger(%arg0 : tensor<3xi64>, %arg1 : tensor<3xi64>) -> i64 {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3xi64>, tensor<3xi64> -> i64
    func.return %0 : i64
}

// -----

// CHECK-LABEL: @vectorMatrixInteger
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3xi64>, %[[arg1:.*]]: tensor<3x2xi64>) -> tensor<2xi64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<2xi64>
// CHECK:   %[[zero:.*]] = arith.constant 0 : i64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : i64) outs(%[[destination]] : tensor<2xi64>) -> tensor<2xi64>
// CHECK:   %[[result:.*]] = linalg.vecmat ins(%[[arg0]], %[[arg1]] : tensor<3xi64>, tensor<3x2xi64>) outs(%[[filled]] : tensor<2xi64>) -> tensor<2xi64>
// CHECK:   return %[[result]]

func.func @vectorMatrixInteger(%arg0 : tensor<3xi64>, %arg1 : tensor<3x2xi64>) -> tensor<2xi64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3xi64>, tensor<3x2xi64> -> tensor<2xi64>
    func.return %0 : tensor<2xi64>
}

// -----

// CHECK-LABEL: @matrixVectorInteger
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x2xi64>, %[[arg1:.*]]: tensor<2xi64>) -> tensor<3xi64>
// CHECK:   %[[transpose_destination:.*]] = tensor.empty() : tensor<2x3xi64>
// CHECK:   %[[transpose:.*]] = linalg.transpose ins(%[[arg0]] : tensor<3x2xi64>) outs(%[[transpose_destination]] : tensor<2x3xi64>) permutation = [1, 0]
// CHECK:   %[[vecmat_destination:.*]] = tensor.empty() : tensor<3xi64>
// CHECK:   %[[zero:.*]] = arith.constant 0 : i64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : i64) outs(%[[vecmat_destination]] : tensor<3xi64>) -> tensor<3xi64>
// CHECK:   %[[result:.*]] = linalg.vecmat ins(%[[arg1]], %[[transpose]] : tensor<2xi64>, tensor<2x3xi64>) outs(%[[filled]] : tensor<3xi64>) -> tensor<3xi64>
// CHECK:   return %[[result]]

func.func @matrixVectorInteger(%arg0 : tensor<3x2xi64>, %arg1 : tensor<2xi64>) -> tensor<3xi64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3x2xi64>, tensor<2xi64> -> tensor<3xi64>
    func.return %0 : tensor<3xi64>
}

// -----

// CHECK-LABEL: @matrixMatrixInteger
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x4xi64>, %[[arg1:.*]]: tensor<4x5xi64>) -> tensor<3x5xi64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<3x5xi64>
// CHECK:   %[[zero:.*]] = arith.constant 0 : i64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : i64) outs(%[[destination]] : tensor<3x5xi64>) -> tensor<3x5xi64>
// CHECK:   %[[result:.*]] = linalg.matmul ins(%[[arg0]], %[[arg1]] : tensor<3x4xi64>, tensor<4x5xi64>) outs(%[[filled]] : tensor<3x5xi64>) -> tensor<3x5xi64>
// CHECK:   return %[[result]]

func.func @matrixMatrixInteger(%arg0 : tensor<3x4xi64>, %arg1 : tensor<4x5xi64>) -> tensor<3x5xi64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3x4xi64>, tensor<4x5xi64> -> tensor<3x5xi64>
    func.return %0 : tensor<3x5xi64>
}

// -----

// CHECK-LABEL: @crossProductReal
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3xf64>, %[[arg1:.*]]: tensor<3xf64>) -> f64
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<f64>
// CHECK:   %[[zero:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : f64) outs(%[[destination]] : tensor<f64>) -> tensor<f64>
// CHECK:   %[[tensor_result:.*]] = linalg.dot ins(%[[arg0]], %[[arg1]] : tensor<3xf64>, tensor<3xf64>) outs(%[[filled]] : tensor<f64>) -> tensor<f64>
// CHECK:   %[[result:.*]] = tensor.extract %[[tensor_result]][]
// CHECK:   return %[[result]]

func.func @crossProductReal(%arg0 : tensor<3xf64>, %arg1 : tensor<3xf64>) -> f64 {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3xf64>, tensor<3xf64> -> f64
    func.return %0 : f64
}

// -----

// CHECK-LABEL: @vectorMatrixReal
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3xf64>, %[[arg1:.*]]: tensor<3x2xf64>) -> tensor<2xf64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<2xf64>
// CHECK:   %[[zero:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : f64) outs(%[[destination]] : tensor<2xf64>) -> tensor<2xf64>
// CHECK:   %[[result:.*]] = linalg.vecmat ins(%[[arg0]], %[[arg1]] : tensor<3xf64>, tensor<3x2xf64>) outs(%[[filled]] : tensor<2xf64>) -> tensor<2xf64>
// CHECK:   return %[[result]]

func.func @vectorMatrixReal(%arg0 : tensor<3xf64>, %arg1 : tensor<3x2xf64>) -> tensor<2xf64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3xf64>, tensor<3x2xf64> -> tensor<2xf64>
    func.return %0 : tensor<2xf64>
}

// -----

// CHECK-LABEL: @matrixVectorReal
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x2xf64>, %[[arg1:.*]]: tensor<2xf64>) -> tensor<3xf64>
// CHECK:   %[[transpose_destination:.*]] = tensor.empty() : tensor<2x3xf64>
// CHECK:   %[[transpose:.*]] = linalg.transpose ins(%[[arg0]] : tensor<3x2xf64>) outs(%[[transpose_destination]] : tensor<2x3xf64>) permutation = [1, 0]
// CHECK:   %[[vecmat_destination:.*]] = tensor.empty() : tensor<3xf64>
// CHECK:   %[[zero:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : f64) outs(%[[vecmat_destination]] : tensor<3xf64>) -> tensor<3xf64>
// CHECK:   %[[result:.*]] = linalg.vecmat ins(%[[arg1]], %[[transpose]] : tensor<2xf64>, tensor<2x3xf64>) outs(%[[filled]] : tensor<3xf64>) -> tensor<3xf64>
// CHECK:   return %[[result]]

func.func @matrixVectorReal(%arg0 : tensor<3x2xf64>, %arg1 : tensor<2xf64>) -> tensor<3xf64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3x2xf64>, tensor<2xf64> -> tensor<3xf64>
    func.return %0 : tensor<3xf64>
}

// -----

// CHECK-LABEL: @matrixMatrixReal
// CHECK-SAME:  (%[[arg0:.*]]: tensor<3x4xf64>, %[[arg1:.*]]: tensor<4x5xf64>) -> tensor<3x5xf64>
// CHECK:   %[[destination:.*]] = tensor.empty() : tensor<3x5xf64>
// CHECK:   %[[zero:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:   %[[filled:.*]] = linalg.fill ins(%[[zero]] : f64) outs(%[[destination]] : tensor<3x5xf64>) -> tensor<3x5xf64>
// CHECK:   %[[result:.*]] = linalg.matmul ins(%[[arg0]], %[[arg1]] : tensor<3x4xf64>, tensor<4x5xf64>) outs(%[[filled]] : tensor<3x5xf64>) -> tensor<3x5xf64>
// CHECK:   return %[[result]]

func.func @matrixMatrixReal(%arg0 : tensor<3x4xf64>, %arg1 : tensor<4x5xf64>) -> tensor<3x5xf64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<3x4xf64>, tensor<4x5xf64> -> tensor<3x5xf64>
    func.return %0 : tensor<3x5xf64>
}

// -----

// CHECK-LABEL: @matrixMatrixDynamic
// CHECK-SAME:  (%[[arg0:.*]]: tensor<?x4xf64>, %[[arg1:.*]]: tensor<4x?xf64>) -> tensor<?x?xf64>
// CHECK-DAG:   %[[zero_index:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[one_index:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[rows:.*]] = tensor.dim %[[arg0]], %[[zero_index]]
// CHECK-DAG:   %[[columns:.*]] = tensor.dim %[[arg1]], %[[one_index]]
// CHECK:       %[[destination:.*]] = tensor.empty(%[[rows]], %[[columns]]) : tensor<?x?xf64>
// CHECK:       %[[zero:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:       %[[filled:.*]] = linalg.fill ins(%[[zero]] : f64) outs(%[[destination]] : tensor<?x?xf64>) -> tensor<?x?xf64>
// CHECK:       %[[result:.*]] = linalg.matmul ins(%[[arg0]], %[[arg1]] : tensor<?x4xf64>, tensor<4x?xf64>) outs(%[[filled]] : tensor<?x?xf64>) -> tensor<?x?xf64>
// CHECK:       return %[[result]]

func.func @matrixMatrixDynamic(%arg0 : tensor<?x4xf64>, %arg1 : tensor<4x?xf64>) -> tensor<?x?xf64> {
    %0 = bmodelica.mul %arg0, %arg1 : tensor<?x4xf64>, tensor<4x?xf64> -> tensor<?x?xf64>
    func.return %0 : tensor<?x?xf64>
}
