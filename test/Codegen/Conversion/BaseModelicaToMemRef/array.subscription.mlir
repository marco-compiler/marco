// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-memref | FileCheck %s

// COM: Scalar indices.

// CHECK-LABEL: @foo
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.array<6x5x4x3x2x!bmodelica.int>) -> !bmodelica.array<4x3x2x!bmodelica.int>
// CHECK: %[[memref:.*]] = builtin.unrealized_conversion_cast %[[arg0]] : !bmodelica.array<6x5x4x3x2x!bmodelica.int> to memref<6x5x4x3x2xi64>
// CHECK: %[[c3:.*]] = arith.constant 3 : index
// CHECK: %[[c2:.*]] = arith.constant 2 : index
// CHECK: %[[subview:.*]] = memref.subview %[[memref]][%[[c3]], %[[c2]], 0, 0, 0] [1, 1, 4, 3, 2] [1, 1, 1, 1, 1] : memref<6x5x4x3x2xi64> to memref<4x3x2xi64, strided<[6, 2, 1], offset: ?>>
// CHECK: %[[result:.*]] = memref.cast %[[subview]] : memref<4x3x2xi64, strided<[6, 2, 1], offset: ?>> to memref<4x3x2xi64>
// CHECK: %[[result_cast:.*]] = builtin.unrealized_conversion_cast %[[result]] : memref<4x3x2xi64> to !bmodelica.array<4x3x2x!bmodelica.int>
// CHECK: return %[[result_cast]] : !bmodelica.array<4x3x2x!bmodelica.int>

func.func @foo(%arg0: !bmodelica.array<6x5x4x3x2x!bmodelica.int>) -> !bmodelica.array<4x3x2x!bmodelica.int> {
    %0 = arith.constant 3 : index
    %1 = arith.constant 2 : index
    %2 = bmodelica.array.subscription %arg0[%0, %1] : !bmodelica.array<6x5x4x3x2x!bmodelica.int>, index, index -> !bmodelica.array<4x3x2x!bmodelica.int>
    func.return %2 : !bmodelica.array<4x3x2x!bmodelica.int>
}

// -----

// COM: Slicing.

// CHECK-LABEL: @foo
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.array<6x5x4x3x2x!bmodelica.int>) -> !bmodelica.array<?x?x4x3x2x!bmodelica.int>
// CHECK: %[[memref:.*]] = builtin.unrealized_conversion_cast %[[arg0]] : !bmodelica.array<6x5x4x3x2x!bmodelica.int> to memref<6x5x4x3x2xi64>
// CHECK-DAG: %[[int_range:.*]] = bmodelica.constant #bmodelica.int_range<3, 10, 2>
// CHECK-DAG: %[[int_range_begin:.*]] = bmodelica.range.begin %[[int_range]]
// CHECK-DAG: %[[int_range_begin_casted:.*]] = bmodelica.cast %[[int_range_begin]] : !bmodelica.int -> index
// CHECK-DAG: %[[int_range_step:.*]] = bmodelica.range.step %[[int_range]]
// CHECK-DAG: %[[int_range_step_casted:.*]] = bmodelica.cast %[[int_range_step]] : !bmodelica.int -> index
// CHECK-DAG: %[[int_range_size:.*]] = bmodelica.range.size %[[int_range]]
// CHECK-DAG: %[[real_range:.*]] = bmodelica.constant #bmodelica.real_range<3.000000e+00, 1.000000e+01, 2.000000e+00>
// CHECK-DAG: %[[real_range_begin:.*]] = bmodelica.range.begin %[[real_range]]
// CHECK-DAG: %[[real_range_begin_casted:.*]] = bmodelica.cast %[[real_range_begin]] : !bmodelica.real -> index
// CHECK-DAG: %[[real_range_step:.*]] = bmodelica.range.step %[[real_range]]
// CHECK-DAG: %[[real_range_step_casted:.*]] = bmodelica.cast %[[real_range_step]] : !bmodelica.real -> index
// CHECK-DAG: %[[real_range_size:.*]] = bmodelica.range.size %[[real_range]]
// CHECK: %[[subview:.*]] = memref.subview %[[memref]][%[[int_range_begin_casted]], %[[real_range_begin_casted]], 0, 0, 0] [%[[int_range_size]], %[[real_range_size]], 4, 3, 2] [%[[int_range_step_casted]], %[[real_range_step_casted]], 1, 1, 1] : memref<6x5x4x3x2xi64> to memref<?x?x4x3x2xi64, strided<[?, ?, 6, 2, 1], offset: ?>>
// CHECK: %[[result:.*]] = memref.cast %[[subview]] : memref<?x?x4x3x2xi64, strided<[?, ?, 6, 2, 1], offset: ?>> to memref<?x?x4x3x2xi64>
// CHECK: %[[result_cast:.*]] = builtin.unrealized_conversion_cast %[[result]] : memref<?x?x4x3x2xi64> to !bmodelica.array<?x?x4x3x2x!bmodelica.int>
// CHECK: return %[[result_cast]] : !bmodelica.array<?x?x4x3x2x!bmodelica.int>

func.func @foo(%arg0: !bmodelica.array<6x5x4x3x2x!bmodelica.int>) -> !bmodelica.array<?x?x4x3x2x!bmodelica.int> {
    %0 = bmodelica.constant #bmodelica.int_range<3, 10, 2> : !bmodelica<range !bmodelica.int>
    %1 = bmodelica.constant #bmodelica.real_range<3.0, 10.0, 2.0> : !bmodelica<range !bmodelica.real>
    %2 = bmodelica.array.subscription %arg0[%0, %1] : !bmodelica.array<6x5x4x3x2x!bmodelica.int>, !bmodelica<range !bmodelica.int>, !bmodelica<range !bmodelica.real> -> !bmodelica.array<?x?x4x3x2x!bmodelica.int>
    func.return %2 : !bmodelica.array<?x?x4x3x2x!bmodelica.int>
}

// -----

// COM: The accesses to a subscription take into account its position.

// CHECK-LABEL: @accesses
// CHECK: %[[subview:.*]] = memref.subview %{{.*}} : memref<3x2xi64> to memref<2xi64, strided<[1], offset: ?>>
// CHECK: %[[value:.*]] = memref.load %[[subview]][%{{.*}}] : memref<2xi64, strided<[1], offset: ?>>
// CHECK: memref.store %[[value]], %[[subview]][%{{.*}}] : memref<2xi64, strided<[1], offset: ?>>

func.func @accesses(%arg0: !bmodelica.array<3x2x!bmodelica.int>, %arg1: index, %arg2: index, %arg3: index) {
    %0 = bmodelica.array.subscription %arg0[%arg1] : !bmodelica.array<3x2x!bmodelica.int>, index -> !bmodelica.array<2x!bmodelica.int>
    %1 = bmodelica.array.load %0[%arg2] : !bmodelica.array<2x!bmodelica.int>
    bmodelica.array.store %0[%arg3], %1 : !bmodelica.array<2x!bmodelica.int>
    func.return
}

// -----

// COM: Nested subscriptions.

// CHECK-LABEL: @nestedSubscriptions
// CHECK: %[[outer:.*]] = memref.subview %{{.*}} : memref<4x3x2xi64> to memref<3x2xi64, strided<[2, 1], offset: ?>>
// CHECK: %[[inner:.*]] = memref.subview %[[outer]]{{.*}} : memref<3x2xi64, strided<[2, 1], offset: ?>> to memref<2xi64, strided<[1], offset: ?>>
// CHECK: memref.load %[[inner]][%{{.*}}]

func.func @nestedSubscriptions(%arg0: !bmodelica.array<4x3x2x!bmodelica.int>, %arg1: index, %arg2: index, %arg3: index) -> !bmodelica.int {
    %0 = bmodelica.array.subscription %arg0[%arg1] : !bmodelica.array<4x3x2x!bmodelica.int>, index -> !bmodelica.array<3x2x!bmodelica.int>
    %1 = bmodelica.array.subscription %0[%arg2] : !bmodelica.array<3x2x!bmodelica.int>, index -> !bmodelica.array<2x!bmodelica.int>
    %2 = bmodelica.array.load %1[%arg3] : !bmodelica.array<2x!bmodelica.int>
    func.return %2 : !bmodelica.int
}
