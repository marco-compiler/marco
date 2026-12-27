// RUN: marco-opt %s --split-input-file --pure-function-inlining | FileCheck %s

// COM: The type of the inlined value is less specific than the one of the call.

bmodelica.function @Foo attributes {inline = true} {
    bmodelica.variable @x : !bmodelica.variable<?x!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<2x!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : tensor<?x!bmodelica.real>
        %1 = bmodelica.constant #bmodelica.int_range<0, 1, 1> : !bmodelica<range index>
        %2 = bmodelica.tensor.view %0[%1] : tensor<?x!bmodelica.real>, !bmodelica<range index> -> tensor<?x!bmodelica.real>
        bmodelica.variable.set @y, %2 : tensor<?x!bmodelica.real>
    }
}

// CHECK-LABEL: @lessSpecificType

bmodelica.model @lessSpecificType {
    bmodelica.variable @a : !bmodelica.variable<5x!bmodelica.real>
    bmodelica.variable @b : !bmodelica.variable<2x!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @a : tensor<5x!bmodelica.real>
            %1 = bmodelica.variable.get @b : tensor<2x!bmodelica.real>
            %2 = bmodelica.call @Foo(%0) : (tensor<5x!bmodelica.real>) -> tensor<2x!bmodelica.real>
            %3 = bmodelica.equation_side %1 : tuple<tensor<2x!bmodelica.real>>
            %4 = bmodelica.equation_side %2 : tuple<tensor<2x!bmodelica.real>>
            bmodelica.equation_sides %3, %4 : tuple<tensor<2x!bmodelica.real>>, tuple<tensor<2x!bmodelica.real>>

            // CHECK: %[[view:.*]] = bmodelica.tensor.view
            // CHECK-SAME: -> tensor<?x!bmodelica.real>
            // CHECK: bmodelica.equation_side %[[view]] : tuple<tensor<?x!bmodelica.real>>
        }
    }
}
