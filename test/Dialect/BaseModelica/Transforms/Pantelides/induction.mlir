// RUN: marco-opt %s --pantelides --verify-diagnostics | FileCheck %s

// COM: x[i] = time * i
// COM: der(x[i]) = y[i]
// COM:
// COM: The first equation is differentiated. The induction has a zero
// COM: derivative.

// CHECK-LABEL: bmodelica.model @Test

// expected-warning @+1 {{the index of the model has been reduced, but the dummy derivatives method is not supported yet: the model may result overdetermined}}
bmodelica.model @Test der = [<@x, @der_x, {[0,2]}>] {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @der_x : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0] attributes {id = "t0"} {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<3x!bmodelica.real>
        %2 = bmodelica.time : !bmodelica.real
        %3 = bmodelica.mul %2, %i0 : !bmodelica.real, index -> !bmodelica.real
        %4 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [%i0] attributes {id = "t1"} {
        %0 = bmodelica.variable.get @der_x : tensor<3x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<3x!bmodelica.real>
        %2 = bmodelica.variable.get @y : tensor<3x!bmodelica.real>
        %3 = bmodelica.tensor.extract %2[%i0] : tensor<3x!bmodelica.real>
        %4 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0, indices = {[0,2]}
        bmodelica.equation_instance %t1, indices = {[0,2]}
    }

    // CHECK:       bmodelica.equation_template inductions = [%[[i0:.*]]] {
    // CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
    // CHECK-NEXT:      %[[der_x_i0:.*]] = bmodelica.tensor.extract %[[der_x]][%[[i0]]]
    // CHECK-NEXT:      bmodelica.time
    // CHECK-NEXT:      %[[i0_real:.*]] = bmodelica.cast %[[i0]] : index -> !bmodelica.real
    // CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[der_x_i0]]
    // CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[i0_real]]
    // CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
    // CHECK-NEXT:  }
}
