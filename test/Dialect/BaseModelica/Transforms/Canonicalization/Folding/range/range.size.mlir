// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @IntegerPositiveStep

func.func @IntegerPositiveStep() -> index {
    %0 = bmodelica.constant #bmodelica.int_range<3, 10, 2>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.int>
    return %1 : index

    // CHECK: %[[cst:.*]] = bmodelica.constant 4 : index
    // CHECK: return %[[cst]]
}

// -----

// CHECK-LABEL: @RealPositiveStep

func.func @RealPositiveStep() -> index {
    %0 = bmodelica.constant #bmodelica.real_range<3.000000e+00, 1.000000e+01, 2.500000e+00>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.real>
    return %1 : index

    // CHECK: %[[cst:.*]] = bmodelica.constant 3 : index
    // CHECK: return %[[cst]]
}

// -----

// CHECK-LABEL: @IntegerNegativeStep

func.func @IntegerNegativeStep() -> index {
    %0 = bmodelica.constant #bmodelica.int_range<10, 3, -2>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.int>
    return %1 : index

    // CHECK: %[[cst:.*]] = bmodelica.constant 4 : index
    // CHECK: return %[[cst]]
}

// -----

// CHECK-LABEL: @RealNegativeStep

func.func @RealNegativeStep() -> index {
    %0 = bmodelica.constant #bmodelica.real_range<1.000000e+01, 3.000000e+00, -2.500000e+00>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.real>
    return %1 : index

    // CHECK: %[[cst:.*]] = bmodelica.constant 3 : index
    // CHECK: return %[[cst]]
}

// -----

// COM: The range is empty, although its bounds are closer than the step.

// CHECK-LABEL: @emptyRange

func.func @emptyRange() -> (index) {
    %0 = bmodelica.constant #bmodelica.int_range<3, 2, 2> : !bmodelica<range !bmodelica.int>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.int>
    func.return %1 : index

    // CHECK-NEXT: %[[result:.*]] = bmodelica.constant 0 : index
    // CHECK-NEXT: return %[[result]]
}

// -----

// COM: The overflow is left to the runtime.

// CHECK-LABEL: @IntegerOverflow

func.func @IntegerOverflow() -> index {
    %0 = bmodelica.constant #bmodelica.int_range<-9223372036854775808, 9223372036854775807, 1>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.int>
    return %1 : index

    // CHECK: %[[result:.*]] = bmodelica.range.size
    // CHECK: return %[[result]]
}

// -----

// COM: The overflow is left to the runtime.

// CHECK-LABEL: @RealOverflow

func.func @RealOverflow() -> index {
    %0 = bmodelica.constant #bmodelica.real_range<0.000000e+00, 1.000000e+300, 1.000000e+00>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.real>
    return %1 : index

    // CHECK: %[[result:.*]] = bmodelica.range.size
    // CHECK: return %[[result]]
}

// -----

// COM: The null step is left to the runtime.

// CHECK-LABEL: @IntegerZeroStep

func.func @IntegerZeroStep() -> index {
    %0 = bmodelica.constant #bmodelica.int_range<5, 3, 0>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.int>
    return %1 : index

    // CHECK: %[[result:.*]] = bmodelica.range.size
    // CHECK: return %[[result]]
}

// -----

// COM: The null step is left to the runtime.

// CHECK-LABEL: @RealZeroStep

func.func @RealZeroStep() -> index {
    %0 = bmodelica.constant #bmodelica.real_range<3.000000e+00, 1.000000e+01, 0.000000e+00>
    %1 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.real>
    return %1 : index

    // CHECK: %[[result:.*]] = bmodelica.range.size
    // CHECK: return %[[result]]
}
