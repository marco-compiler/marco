// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @viewOfIndexView
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x4x3xi64>, %[[arg1:.*]]: index, %[[arg2:.*]]: index)
// CHECK: %[[view:.*]] = bmodelica.tensor.view %[[arg0]][%[[arg1]], %[[arg2]]]
// CHECK: return %[[view]]

func.func @viewOfIndexView(%arg0: tensor<5x4x3xi64>, %arg1: index, %arg2: index) -> tensor<3xi64> {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<5x4x3xi64>, index -> tensor<4x3xi64>
    %1 = bmodelica.tensor.view %0[%arg2] : tensor<4x3xi64>, index -> tensor<3xi64>
    func.return %1 : tensor<3xi64>
}

// -----

// COM: The indices of a view of a range view refer to the elements of the
// COM: range, and thus the views are not merged.

// CHECK-LABEL: @viewOfRangeView
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x4xi64>, %[[arg1:.*]]: !bmodelica<range index>, %[[arg2:.*]]: index)
// CHECK: %[[rangeView:.*]] = bmodelica.tensor.view %[[arg0]][%[[arg1]]]
// CHECK: %[[view:.*]] = bmodelica.tensor.view %[[rangeView]][%[[arg2]]]
// CHECK: return %[[view]]

func.func @viewOfRangeView(%arg0: tensor<5x4xi64>, %arg1: !bmodelica<range index>, %arg2: index) -> tensor<4xi64> {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<5x4xi64>, !bmodelica<range index> -> tensor<?x4xi64>
    %1 = bmodelica.tensor.view %0[%arg2] : tensor<?x4xi64>, index -> tensor<4xi64>
    func.return %1 : tensor<4xi64>
}

// -----

// COM: The indices and ranges of a view of a range view refer to the elements
// COM: of the range, and thus the views are not merged.

// CHECK-LABEL: @rangeViewOfRangeView
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x4xi64>, %[[arg1:.*]]: !bmodelica<range index>, %[[arg2:.*]]: index, %[[arg3:.*]]: !bmodelica<range index>)
// CHECK: %[[rangeView:.*]] = bmodelica.tensor.view %[[arg0]][%[[arg1]]]
// CHECK: %[[view:.*]] = bmodelica.tensor.view %[[rangeView]][%[[arg2]], %[[arg3]]]
// CHECK: return %[[view]]

func.func @rangeViewOfRangeView(%arg0: tensor<5x4xi64>, %arg1: !bmodelica<range index>, %arg2: index, %arg3: !bmodelica<range index>) -> tensor<?xi64> {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<5x4xi64>, !bmodelica<range index> -> tensor<?x4xi64>
    %1 = bmodelica.tensor.view %0[%arg2, %arg3] : tensor<?x4xi64>, index, !bmodelica<range index> -> tensor<?xi64>
    func.return %1 : tensor<?xi64>
}

// -----

// CHECK-LABEL: @extractOfIndexView
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x4xi64>, %[[arg1:.*]]: index, %[[arg2:.*]]: index)
// CHECK: %[[extract:.*]] = bmodelica.tensor.extract %[[arg0]][%[[arg1]], %[[arg2]]]
// CHECK: return %[[extract]]

func.func @extractOfIndexView(%arg0: tensor<5x4xi64>, %arg1: index, %arg2: index) -> i64 {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<5x4xi64>, index -> tensor<4xi64>
    %1 = bmodelica.tensor.extract %0[%arg2] : tensor<4xi64>
    func.return %1 : i64
}

// -----

// COM: The indices of an extraction from a range view refer to the elements
// COM: of the range, and thus the view is not merged.

// CHECK-LABEL: @extractOfRangeView
// CHECK-SAME: (%[[arg0:.*]]: tensor<5xi64>, %[[arg1:.*]]: !bmodelica<range index>, %[[arg2:.*]]: index)
// CHECK: %[[rangeView:.*]] = bmodelica.tensor.view %[[arg0]][%[[arg1]]]
// CHECK: %[[extract:.*]] = bmodelica.tensor.extract %[[rangeView]][%[[arg2]]]
// CHECK: return %[[extract]]

func.func @extractOfRangeView(%arg0: tensor<5xi64>, %arg1: !bmodelica<range index>, %arg2: index) -> i64 {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<5xi64>, !bmodelica<range index> -> tensor<?xi64>
    %1 = bmodelica.tensor.extract %0[%arg2] : tensor<?xi64>
    func.return %1 : i64
}

// -----

// COM: Only the views preceding the range view are merged.

// CHECK-LABEL: @viewChainWithRangeView
// CHECK-SAME: (%[[arg0:.*]]: tensor<6x5x4xi64>, %[[arg1:.*]]: index, %[[arg2:.*]]: !bmodelica<range index>, %[[arg3:.*]]: index, %[[arg4:.*]]: index)
// CHECK: %[[rangeView:.*]] = bmodelica.tensor.view %[[arg0]][%[[arg1]], %[[arg2]]]
// CHECK: %[[extract:.*]] = bmodelica.tensor.extract %[[rangeView]][%[[arg3]], %[[arg4]]]
// CHECK: return %[[extract]]

func.func @viewChainWithRangeView(%arg0: tensor<6x5x4xi64>, %arg1: index, %arg2: !bmodelica<range index>, %arg3: index, %arg4: index) -> i64 {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<6x5x4xi64>, index -> tensor<5x4xi64>
    %1 = bmodelica.tensor.view %0[%arg2] : tensor<5x4xi64>, !bmodelica<range index> -> tensor<?x4xi64>
    %2 = bmodelica.tensor.view %1[%arg3] : tensor<?x4xi64>, index -> tensor<4xi64>
    %3 = bmodelica.tensor.extract %2[%arg4] : tensor<4xi64>
    func.return %3 : i64
}
