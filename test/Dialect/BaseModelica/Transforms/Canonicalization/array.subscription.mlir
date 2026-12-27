// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @test
// CHECK-SAME: (%[[arg:.*]]: !bmodelica.array<2x3x4x5x6x!bmodelica.int>)

func.func @test(%arg0: !bmodelica.array<2x3x4x5x6x!bmodelica.int>) -> (!bmodelica.array<6x!bmodelica.int>) {
    %0 = bmodelica.constant 0 : index
    %1 = bmodelica.constant 1 : index
    %2 = bmodelica.constant 2 : index
    %3 = bmodelica.constant 3 : index
    %5 = bmodelica.array.subscription %arg0[%0, %1] : !bmodelica.array<2x3x4x5x6x!bmodelica.int>, index, index -> !bmodelica.array<4x5x6x!bmodelica.int>
    %6 = bmodelica.array.subscription %5[%2, %3] : !bmodelica.array<4x5x6x!bmodelica.int>, index, index -> !bmodelica.array<6x!bmodelica.int>
    return %6 : !bmodelica.array<6x!bmodelica.int>

    // CHECK-DAG: %[[cst_0:.*]] = bmodelica.constant 0 : index
    // CHECK-DAG: %[[cst_1:.*]] = bmodelica.constant 1 : index
    // CHECK-DAG: %[[cst_2:.*]] = bmodelica.constant 2 : index
    // CHECK-DAG: %[[cst_3:.*]] = bmodelica.constant 3 : index
    // CHECK: %[[result:.*]] = bmodelica.array.subscription %[[arg]][%[[cst_0]], %[[cst_1]], %[[cst_2]], %[[cst_3]]]
    // CHECK: return %[[result]]
}

// -----

// COM: The indices of a subscription of a range subscription refer to the
// COM: elements of the range, and thus the subscriptions are not merged.

// CHECK-LABEL: @rangeSubscription
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.array<5x4xi64>, %[[arg1:.*]]: !bmodelica<range index>, %[[arg2:.*]]: index)
// CHECK: %[[rangeSubscription:.*]] = bmodelica.array.subscription %[[arg0]][%[[arg1]]]
// CHECK: %[[result:.*]] = bmodelica.array.subscription %[[rangeSubscription]][%[[arg2]]]
// CHECK: return %[[result]]

func.func @rangeSubscription(%arg0: !bmodelica.array<5x4xi64>, %arg1: !bmodelica<range index>, %arg2: index) -> !bmodelica.array<4xi64> {
    %0 = bmodelica.array.subscription %arg0[%arg1] : !bmodelica.array<5x4xi64>, !bmodelica<range index> -> !bmodelica.array<?x4xi64>
    %1 = bmodelica.array.subscription %0[%arg2] : !bmodelica.array<?x4xi64>, index -> !bmodelica.array<4xi64>
    return %1 : !bmodelica.array<4xi64>
}

// -----

// COM: The indices and ranges of a subscription of a range subscription refer
// COM: to the elements of the range, and thus the subscriptions are not merged.

// CHECK-LABEL: @rangeSubscriptionOfRangeSubscription
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.array<5x4xi64>, %[[arg1:.*]]: !bmodelica<range index>, %[[arg2:.*]]: index, %[[arg3:.*]]: !bmodelica<range index>)
// CHECK: %[[rangeSubscription:.*]] = bmodelica.array.subscription %[[arg0]][%[[arg1]]]
// CHECK: %[[result:.*]] = bmodelica.array.subscription %[[rangeSubscription]][%[[arg2]], %[[arg3]]]
// CHECK: return %[[result]]

func.func @rangeSubscriptionOfRangeSubscription(%arg0: !bmodelica.array<5x4xi64>, %arg1: !bmodelica<range index>, %arg2: index, %arg3: !bmodelica<range index>) -> !bmodelica.array<?xi64> {
    %0 = bmodelica.array.subscription %arg0[%arg1] : !bmodelica.array<5x4xi64>, !bmodelica<range index> -> !bmodelica.array<?x4xi64>
    %1 = bmodelica.array.subscription %0[%arg2, %arg3] : !bmodelica.array<?x4xi64>, index, !bmodelica<range index> -> !bmodelica.array<?xi64>
    return %1 : !bmodelica.array<?xi64>
}

// -----

// COM: Only the subscriptions preceding the range subscription are merged.

// CHECK-LABEL: @subscriptionChainWithRange
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.array<6x5x4xi64>, %[[arg1:.*]]: index, %[[arg2:.*]]: !bmodelica<range index>, %[[arg3:.*]]: index)
// CHECK: %[[rangeSubscription:.*]] = bmodelica.array.subscription %[[arg0]][%[[arg1]], %[[arg2]]]
// CHECK: %[[result:.*]] = bmodelica.array.subscription %[[rangeSubscription]][%[[arg3]]]
// CHECK: return %[[result]]

func.func @subscriptionChainWithRange(%arg0: !bmodelica.array<6x5x4xi64>, %arg1: index, %arg2: !bmodelica<range index>, %arg3: index) -> !bmodelica.array<4xi64> {
    %0 = bmodelica.array.subscription %arg0[%arg1] : !bmodelica.array<6x5x4xi64>, index -> !bmodelica.array<5x4xi64>
    %1 = bmodelica.array.subscription %0[%arg2] : !bmodelica.array<5x4xi64>, !bmodelica<range index> -> !bmodelica.array<?x4xi64>
    %2 = bmodelica.array.subscription %1[%arg3] : !bmodelica.array<?x4xi64>, index -> !bmodelica.array<4xi64>
    return %2 : !bmodelica.array<4xi64>
}
