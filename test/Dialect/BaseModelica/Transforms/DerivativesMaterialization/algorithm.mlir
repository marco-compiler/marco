// RUN: marco-opt %s --split-input-file --derivatives-materialization --canonicalize | FileCheck %s

// CHECK-LABEL: @scalarVariable
// CHECK-SAME:  der = [<@x, @der_x>]

bmodelica.model @scalarVariable {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.variable.get @x : !bmodelica.real
            %1 = bmodelica.der %0 : !bmodelica.real -> !bmodelica.real
            bmodelica.variable.set @y, %1 : !bmodelica.real
        }

        // CHECK:       bmodelica.algorithm {
        // CHECK-NEXT:      %[[der_x:.*]] = bmodelica.variable.get @der_x : !bmodelica.real
        // CHECK-NEXT:      bmodelica.variable.set @y, %[[der_x]]
        // CHECK-NEXT:  }
    }

    // CHECK: bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
}

// -----

// CHECK-LABEL: @arrayVariable

bmodelica.model @arrayVariable {
    bmodelica.variable @x : !bmodelica.variable<5x!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.variable.get @x : tensor<5x!bmodelica.real>
            %1 = bmodelica.constant 3 : index
            %2 = bmodelica.tensor.extract %0[%1] : tensor<5x!bmodelica.real>
            %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
            bmodelica.variable.set @x[%1 : index], %3 : !bmodelica.real
        }

        // CHECK:       bmodelica.algorithm {
        // CHECK-DAG:       %[[index:.*]] = bmodelica.constant 3 : index
        // CHECK-DAG:       %[[der_x:.*]] = bmodelica.variable.get @der_x
        // CHECK-NEXT:      %[[extract:.*]] = bmodelica.tensor.extract %[[der_x]][%[[index]]]
        // CHECK-NEXT:      bmodelica.variable.set @x[%[[index]] : index], %[[extract]]
        // CHECK-NEXT:  }
    }
}

// -----

// COM: Array variable with not all indices being derived. The remaining indices
// COM: are intentionally considered as being derived, as per Modelica
// COM: specification.

// CHECK-LABEL: @partialArrayVariable

bmodelica.model @partialArrayVariable {
    bmodelica.variable @x : !bmodelica.variable<5x!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.algorithm {
            %0 = bmodelica.variable.get @x : tensor<5x!bmodelica.real>
            %1 = bmodelica.constant 3 : index
            %2 = bmodelica.tensor.extract %0[%1] : tensor<5x!bmodelica.real>
            %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
            bmodelica.variable.set @x[%1 : index], %3 : !bmodelica.real
        }
    }

    // CHECK-NOT:   bmodelica.equation_template
}
