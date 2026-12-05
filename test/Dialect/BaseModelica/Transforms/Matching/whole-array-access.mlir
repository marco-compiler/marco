// RUN: marco-opt %s --split-input-file --match | FileCheck %s

// COM: An equation matched with an element within a reduction is rewritten to
// COM: access that element on its own, and the remaining elements as slices.

// COM: x[0] = 0
// COM: x[1] = 0
// COM: sum(x) = 0

// CHECK-LABEL: @last
// CHECK:       bmodelica.sum %{{.*}} : tensor<3x!bmodelica.real>
// CHECK:       %[[t:.*]] = bmodelica.equation_template inductions = [] {
// CHECK-DAG:   %[[x:.*]] = bmodelica.variable.get @x
// CHECK-DAG:   %[[two:.*]] = bmodelica.constant 2 : index
// CHECK-DAG:   %[[element:.*]] = bmodelica.tensor.extract %[[x]][%[[two]]]
// CHECK-DAG:   %[[range:.*]] = bmodelica.constant #bmodelica.int_range<0, 1, 1>
// CHECK-DAG:   %[[slice:.*]] = bmodelica.tensor.view %[[x]][%[[range]]] : tensor<3x!bmodelica.real>, !bmodelica<range index> -> tensor<2x!bmodelica.real>
// CHECK-DAG:   %[[sum:.*]] = bmodelica.sum %[[slice]]
// CHECK:       %[[add:.*]] = bmodelica.add %[[element]], %[[sum]]
// CHECK:       %[[lhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK:       bmodelica.equation_instance %[[t]], match = <@x, {[2,2]}>

bmodelica.model @last {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 0 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 1 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t2 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.sum %0 : tensor<3x!bmodelica.real> -> !bmodelica.real
        %2 = bmodelica.constant #bmodelica<real 0.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1
        bmodelica.equation_instance %t2
    }
}

// -----

// COM: x[0] = 0
// COM: x[2] = 0
// COM: sum(x) = 0

// CHECK-LABEL: @middle
// CHECK:       bmodelica.sum %{{.*}} : tensor<3x!bmodelica.real>
// CHECK:       %[[t:.*]] = bmodelica.equation_template inductions = [] {
// CHECK-DAG:   %[[x:.*]] = bmodelica.variable.get @x
// CHECK-DAG:   %[[zero:.*]] = bmodelica.constant 0 : index
// CHECK-DAG:   %[[one:.*]] = bmodelica.constant 1 : index
// CHECK-DAG:   %[[element:.*]] = bmodelica.tensor.extract %[[x]][%[[one]]]
// CHECK-DAG:   %[[first:.*]] = bmodelica.tensor.extract %[[x]][%[[zero]]]
// CHECK:       %[[add0:.*]] = bmodelica.add %[[element]], %[[first]]
// CHECK-DAG:   %[[two:.*]] = bmodelica.constant 2 : index
// CHECK-DAG:   %[[last:.*]] = bmodelica.tensor.extract %[[x]][%[[two]]]
// CHECK:       %[[add1:.*]] = bmodelica.add %[[add0]], %[[last]]
// CHECK:       %[[lhs:.*]] = bmodelica.equation_side %[[add1]]
// CHECK:       bmodelica.equation_instance %[[t]], match = <@x, {[1,1]}>

bmodelica.model @middle {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 0 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 2 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t2 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.sum %0 : tensor<3x!bmodelica.real> -> !bmodelica.real
        %2 = bmodelica.constant #bmodelica<real 0.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1
        bmodelica.equation_instance %t2
    }
}

// -----

// COM: x[0] = 0
// COM: x[1] = 0
// COM: product(x) = 0

// CHECK-LABEL: @product
// CHECK:       bmodelica.product %{{.*}} : tensor<3x!bmodelica.real>
// CHECK:       %[[t:.*]] = bmodelica.equation_template inductions = [] {
// CHECK-DAG:   %[[x:.*]] = bmodelica.variable.get @x
// CHECK-DAG:   %[[two:.*]] = bmodelica.constant 2 : index
// CHECK-DAG:   %[[element:.*]] = bmodelica.tensor.extract %[[x]][%[[two]]]
// CHECK-DAG:   %[[range:.*]] = bmodelica.constant #bmodelica.int_range<0, 1, 1>
// CHECK-DAG:   %[[slice:.*]] = bmodelica.tensor.view %[[x]][%[[range]]] : tensor<3x!bmodelica.real>, !bmodelica<range index> -> tensor<2x!bmodelica.real>
// CHECK-DAG:   %[[product:.*]] = bmodelica.product %[[slice]]
// CHECK:       %[[mul:.*]] = bmodelica.mul %[[element]], %[[product]]
// CHECK:       %[[lhs:.*]] = bmodelica.equation_side %[[mul]]
// CHECK:       bmodelica.equation_instance %[[t]], match = <@x, {[2,2]}>

bmodelica.model @product {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 0 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant 1 : index
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.tensor.extract %1[%0] : tensor<3x!bmodelica.real>
        %3 = bmodelica.constant #bmodelica<real 0.0>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t2 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.product %0 : tensor<3x!bmodelica.real> -> !bmodelica.real
        %2 = bmodelica.constant #bmodelica<real 0.0>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1
        bmodelica.equation_instance %t2
    }
}
