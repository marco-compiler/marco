// RUN: marco-opt %s --split-input-file --derivatives-materialization --verify-diagnostics | FileCheck %s

// COM: The derivative of an expression is computed with the chain rule, so
// COM: that only the derivatives of the variables are materialized.

// CHECK-LABEL: @equation
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.sin %[[x]]
// CHECK-NEXT:      %[[cos:.*]] = bmodelica.cos %[[x]]
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul_ew %[[cos]], %[[der_x]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[mul]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK:       bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>

bmodelica.model @equation {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        %2 = bmodelica.sin %0 : !bmodelica.real -> !bmodelica.real
        %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The derivatives of the parameters are zero, and no derivative variable
// COM: is created for them.

// CHECK-LABEL: @parameter
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[p:.*]] = bmodelica.variable.get @p
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.mul %[[p]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[zero]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[p]], %[[der_x]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK-NOT:   bmodelica.variable @der_p

bmodelica.model @parameter {
    bmodelica.variable @p : !bmodelica.variable<!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @p : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @y : !bmodelica.real
        %3 = bmodelica.mul %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.der %3 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The derivatives of the constants are zero.

// CHECK-LABEL: @constant
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[two:.*]] = bmodelica.constant #bmodelica<real 2.000000e+00>
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.mul %[[two]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[zero]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[two]], %[[der_x]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }

bmodelica.model @constant {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.constant #bmodelica<real 2.0>
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @y : !bmodelica.real
        %3 = bmodelica.mul %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.der %3 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The derivative of the time is one.

// CHECK-LABEL: @time
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[time:.*]] = bmodelica.time
// CHECK-NEXT:      %[[one:.*]] = bmodelica.constant #bmodelica<real 1.000000e+00>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.mul %[[time]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[one]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[time]], %[[der_x]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }

bmodelica.model @time {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.time : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @y : !bmodelica.real
        %3 = bmodelica.mul %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.der %3 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The indices of the array elements are not derived, and only the
// COM: accessed indices of the array are derived.

// CHECK-LABEL: @arrayElement
// CHECK-SAME:  der = [<@x, @der_x, {[0,2]}>]
// CHECK:       bmodelica.equation_template inductions = [%[[i0:.*]]] {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[x_i0:.*]] = bmodelica.tensor.extract %[[x]][%[[i0]]]
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[der_x_view:.*]] = bmodelica.tensor.view %[[der_x]][%[[i0]]]
// CHECK-NEXT:      %[[der_x_i0:.*]] = bmodelica.tensor.extract %[[der_x_view]][]
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      %[[y_i0:.*]] = bmodelica.tensor.extract %[[y]][%[[i0]]]
// CHECK-NEXT:      bmodelica.sin %[[x_i0]]
// CHECK-NEXT:      %[[cos:.*]] = bmodelica.cos %[[x_i0]]
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul_ew %[[cos]], %[[der_x_i0]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y_i0]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[mul]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK:       bmodelica.variable @der_x : !bmodelica.variable<3x!bmodelica.real>

bmodelica.model @arrayElement {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<3x!bmodelica.real>
        %2 = bmodelica.variable.get @y : tensor<3x!bmodelica.real>
        %3 = bmodelica.tensor.extract %2[%i0] : tensor<3x!bmodelica.real>
        %4 = bmodelica.sin %1 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.der %4 : !bmodelica.real -> !bmodelica.real
        %6 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
        bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0, indices = {[0,2]}
    }
}

// -----

// COM: The inductions don't depend on time, and have thus a zero derivative.

// CHECK-LABEL: @induction
// CHECK-SAME:  der = [<@x, @der_x, {[0,2]}>]
// CHECK:       bmodelica.equation_template inductions = [%[[i0:.*]]] {
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[x_i0:.*]] = bmodelica.tensor.extract %[[x]][%[[i0]]]
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[der_x_view:.*]] = bmodelica.tensor.view %[[der_x]][%[[i0]]]
// CHECK-NEXT:      %[[der_x_i0:.*]] = bmodelica.tensor.extract %[[der_x_view]][]
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      %[[y_i0:.*]] = bmodelica.tensor.extract %[[y]][%[[i0]]]
// CHECK-NEXT:      bmodelica.mul %[[x_i0]], %[[i0]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[der_x_i0]], %[[i0]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[x_i0]], %[[zero]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y_i0]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }

bmodelica.model @induction {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [%i0] {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.tensor.extract %0[%i0] : tensor<3x!bmodelica.real>
        %2 = bmodelica.variable.get @y : tensor<3x!bmodelica.real>
        %3 = bmodelica.tensor.extract %2[%i0] : tensor<3x!bmodelica.real>
        %4 = bmodelica.mul %1, %i0 : !bmodelica.real, index -> !bmodelica.real
        %5 = bmodelica.der %4 : !bmodelica.real -> !bmodelica.real
        %6 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
        bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0, indices = {[0,2]}
    }
}

// -----

// COM: The Integer variables are piecewise constant, and have thus a zero
// COM: derivative. No derivative variable is created for them.

// CHECK-LABEL: @integerVariable
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[n:.*]] = bmodelica.variable.get @n
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.mul %[[n]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[zero]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[n]], %[[der_x]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK-NOT:   bmodelica.variable @der_n

bmodelica.model @integerVariable {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @n : !bmodelica.int
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @y : !bmodelica.real
        %3 = bmodelica.mul %0, %1 : !bmodelica.int, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.der %3 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The discrete variables are piecewise constant, and have thus a zero
// COM: derivative. No derivative variable is created for them.

// CHECK-LABEL: @discreteVariable
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[n:.*]] = bmodelica.variable.get @n
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.mul %[[n]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[zero]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[n]], %[[der_x]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK-NOT:   bmodelica.variable @der_n

bmodelica.model @discreteVariable {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.real, discrete>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @n : !bmodelica.real
        %1 = bmodelica.variable.get @x : !bmodelica.real
        %2 = bmodelica.variable.get @y : !bmodelica.real
        %3 = bmodelica.mul %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.der %3 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
        bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The derivative of an array parameter is an array of zeros.

// CHECK-LABEL: @arrayParameter
// CHECK-SAME:  der = [<@x, @der_x, {[0,2]}>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[p:.*]] = bmodelica.variable.get @p
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[zeros:.*]] = bmodelica.tensor.broadcast %[[zero]] : !bmodelica.real -> tensor<3x!bmodelica.real>
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      bmodelica.mul_ew %[[p]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul_ew %[[zeros]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul_ew %[[p]], %[[der_x]]
// CHECK-NEXT:      %[[add:.*]] = bmodelica.add_ew %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[add]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK-NOT:   bmodelica.variable @der_p

bmodelica.model @arrayParameter {
    bmodelica.variable @p : !bmodelica.variable<3x!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<3x!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @p : tensor<3x!bmodelica.real>
        %1 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %2 = bmodelica.variable.get @y : tensor<3x!bmodelica.real>
        %3 = bmodelica.mul_ew %0, %1 : tensor<3x!bmodelica.real>, tensor<3x!bmodelica.real> -> tensor<3x!bmodelica.real>
        %4 = bmodelica.der %3 : tensor<3x!bmodelica.real> -> tensor<3x!bmodelica.real>
        %5 = bmodelica.equation_side %2 : tuple<tensor<3x!bmodelica.real>>
        %6 = bmodelica.equation_side %4 : tuple<tensor<3x!bmodelica.real>>
        bmodelica.equation_sides %5, %6 : tuple<tensor<3x!bmodelica.real>>, tuple<tensor<3x!bmodelica.real>>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// CHECK-LABEL: @algorithm
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      bmodelica.sin %[[x]]
// CHECK-NEXT:      %[[cos:.*]] = bmodelica.cos %[[x]]
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul_ew %[[cos]], %[[der_x]]
// CHECK-NEXT:      bmodelica.variable.set @y, %[[mul]]
// CHECK-NEXT:  }
// CHECK:       bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>

bmodelica.model @algorithm {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.variable.get @x : !bmodelica.real
            %1 = bmodelica.sin %0 : !bmodelica.real -> !bmodelica.real
            %2 = bmodelica.der %1 : !bmodelica.real -> !bmodelica.real
            bmodelica.variable.set @y, %2 : !bmodelica.real
        }
    }
}

// -----

// COM: The derivative of an expression containing an operation without
// COM: derivative can't be computed.

bmodelica.model @nonDerivable {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @y : !bmodelica.real
        %2 = bmodelica.external_call @f(%0) : (!bmodelica.real) -> !bmodelica.real
        // expected-error @+1 {{the derivative of the expression can't be computed}}
        %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
        %4 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}

// -----

// COM: The derivative of a block argument whose owner does not define it
// COM: can't be computed.

bmodelica.model @nonDerivableBlockArgument {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.constant 0 : index
            bmodelica.for (%0 : index) condition {
            ^bb0(%i: index):
                %1 = bmodelica.constant 3 : index
                %2 = bmodelica.lt %i, %1 : (index, index) -> !bmodelica.bool
                bmodelica.condition (%2 : !bmodelica.bool) %i : index
            } body {
            ^bb0(%i: index):
                %1 = bmodelica.variable.get @x : !bmodelica.real
                %2 = bmodelica.mul %1, %i : !bmodelica.real, index -> !bmodelica.real
                // expected-error @+1 {{the derivative of the expression can't be computed}}
                %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
                bmodelica.variable.set @y, %3 : !bmodelica.real
                bmodelica.yield %i : index
            } step {
            ^bb0(%i: index):
                %1 = bmodelica.constant 1 : index
                %2 = bmodelica.add %i, %1 : index, index -> index
                bmodelica.yield %2 : index
            }
        }
    }
}

// -----

// COM: The variables appearing only within operations with a zero derivative,
// COM: or within conditions, are not derived.

// CHECK-LABEL: @zeroDerivative
// CHECK-SAME:  der = [<@x, @der_x>]
// CHECK:       bmodelica.equation_template inductions = [] {
// CHECK-NEXT:      %[[c:.*]] = bmodelica.variable.get @c
// CHECK-NEXT:      %[[w:.*]] = bmodelica.variable.get @w
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      %[[floor:.*]] = bmodelica.floor %[[w]]
// CHECK-NEXT:      %[[der_floor:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul %[[floor]], %[[x]]
// CHECK-NEXT:      %[[mul0:.*]] = bmodelica.mul %[[der_floor]], %[[x]]
// CHECK-NEXT:      %[[mul1:.*]] = bmodelica.mul %[[floor]], %[[der_x]]
// CHECK-NEXT:      %[[der_mul:.*]] = bmodelica.add %[[mul0]], %[[mul1]]
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[der_zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK-NEXT:      %[[condition:.*]] = bmodelica.gt %[[c]], %[[zero]]
// CHECK-NEXT:      bmodelica.select (%[[condition]] : !bmodelica.bool), (%[[mul]] : !bmodelica.real), (%[[zero]] : !bmodelica.real)
// CHECK-NEXT:      %[[der_select:.*]] = bmodelica.select (%[[condition]] : !bmodelica.bool), (%[[der_mul]] : !bmodelica.real), (%[[der_zero]] : !bmodelica.real)
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[y]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[der_select]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }
// CHECK-NOT:   bmodelica.variable @der_c
// CHECK-NOT:   bmodelica.variable @der_w

bmodelica.model @zeroDerivative {
    bmodelica.variable @c : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @w : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] {
        %0 = bmodelica.variable.get @c : !bmodelica.real
        %1 = bmodelica.variable.get @w : !bmodelica.real
        %2 = bmodelica.variable.get @x : !bmodelica.real
        %3 = bmodelica.variable.get @y : !bmodelica.real
        %4 = bmodelica.floor %1 : !bmodelica.real -> !bmodelica.real
        %5 = bmodelica.mul %4, %2 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %6 = bmodelica.constant #bmodelica<real 0.0> : !bmodelica.real
        %7 = bmodelica.gt %0, %6 : (!bmodelica.real, !bmodelica.real) -> !bmodelica.bool
        %8 = bmodelica.select (%7 : !bmodelica.bool), (%5 : !bmodelica.real), (%6 : !bmodelica.real) -> !bmodelica.real
        %9 = bmodelica.der %8 : !bmodelica.real -> !bmodelica.real
        %10 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
        %11 = bmodelica.equation_side %9 : tuple<!bmodelica.real>
        bmodelica.equation_sides %10, %11 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
    }
}
