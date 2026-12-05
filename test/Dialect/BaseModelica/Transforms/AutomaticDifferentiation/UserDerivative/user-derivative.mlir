// RUN: marco-opt %s --auto-diff | FileCheck %s

// COM: The derivatives provided by the user are kept, and used to derive the
// COM: calls to their functions. Their inputs are the ones of the function
// COM: followed by their derivatives.

// CHECK:       bmodelica.function @df {
// CHECK-NOT:   bmodelica.function @df

// CHECK-LABEL: bmodelica.function @pder_g
// CHECK:           %[[x:.*]] = bmodelica.variable.get @x
// CHECK:           %[[seed:.*]] = bmodelica.variable.get @pder_x_{{[0-9]+}}
// CHECK:           bmodelica.call @df(%[[x]], %[[seed]])
// CHECK-NOT:       bmodelica.call @pder_f

bmodelica.function @f attributes {derivative = #bmodelica<func_der "df", 1>} {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.mul %0, %0 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %1 : !bmodelica.real
    }
}

bmodelica.function @df {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @dx : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @dy : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @dx : !bmodelica.real
        %2 = bmodelica.constant #bmodelica<real 2.0>
        %3 = bmodelica.mul %2, %0 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.mul %3, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @dy, %4 : !bmodelica.real
    }
}

bmodelica.function @g {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.call @f(%0) : (!bmodelica.real) -> !bmodelica.real
        bmodelica.variable.set @y, %1 : !bmodelica.real
    }
}

bmodelica.der_function @g_x {derivedFunction = @g, independentVars = ["x"]}
