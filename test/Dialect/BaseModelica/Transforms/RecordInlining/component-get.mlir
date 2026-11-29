// RUN: marco-opt %s --split-input-file --inline-records | FileCheck %s

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

// CHECK-LABEL: @extract

bmodelica.model @extract {
    bmodelica.variable @r : !bmodelica.variable<3x!bmodelica<record @R>>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @r : tensor<3x!bmodelica<record @R>>
            %1 = bmodelica.constant 0 : index
            %2 = bmodelica.tensor.extract %0[%1] : tensor<3x!bmodelica<record @R>>
            %3 = bmodelica.component_get %2, @x : !bmodelica<record @R> -> !bmodelica.real
            %4 = bmodelica.component_get %2, @y : !bmodelica<record @R> -> !bmodelica.real
            %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
            %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
            bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>

            // CHECK-DAG:   %[[index:.*]] = bmodelica.constant 0 : index
            // CHECK-DAG:   %[[x:.*]] = bmodelica.variable.get @r.x : tensor<3x!bmodelica.real>
            // CHECK-DAG:   %[[x_extract:.*]] = bmodelica.tensor.extract %[[x]][%[[index]]]
            // CHECK-DAG:   %[[y:.*]] = bmodelica.variable.get @r.y : tensor<3x!bmodelica.real>
            // CHECK-DAG:   %[[y_extract:.*]] = bmodelica.tensor.extract %[[y]][%[[index]]]
            // CHECK-DAG:   %[[lhs:.*]] = bmodelica.equation_side %[[x_extract]]
            // CHECK-DAG:   %[[rhs:.*]] = bmodelica.equation_side %[[y_extract]]
            // CHECK:       bmodelica.equation_sides %[[lhs]], %[[rhs]]
        }
    }
}

// -----

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

// CHECK-LABEL: @viewAndExtract

bmodelica.model @viewAndExtract {
    bmodelica.variable @r : !bmodelica.variable<3x5x!bmodelica<record @R>>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @r : tensor<3x5x!bmodelica<record @R>>
            %1 = bmodelica.constant 0 : index
            %2 = bmodelica.tensor.view %0[%1] : tensor<3x5x!bmodelica<record @R>>, index -> tensor<5x!bmodelica<record @R>>
            %3 = bmodelica.tensor.extract %2[%1] : tensor<5x!bmodelica<record @R>>
            %4 = bmodelica.component_get %3, @x : !bmodelica<record @R> -> !bmodelica.real
            %5 = bmodelica.component_get %3, @y : !bmodelica<record @R> -> !bmodelica.real
            %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
            %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
            bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>

            // CHECK-DAG:   %[[index:.*]] = bmodelica.constant 0 : index
            // CHECK-DAG:   %[[x:.*]] = bmodelica.variable.get @r.x : tensor<3x5x!bmodelica.real>
            // CHECK-DAG:   %[[x_view:.*]] = bmodelica.tensor.view %[[x]][%[[index]]]
            // CHECK-DAG:   %[[x_extract:.*]] = bmodelica.tensor.extract %[[x_view]][%[[index]]]
            // CHECK-DAG:   %[[y:.*]] = bmodelica.variable.get @r.y : tensor<3x5x!bmodelica.real>
            // CHECK-DAG:   %[[y_view:.*]] = bmodelica.tensor.view %[[y]][%[[index]]]
            // CHECK-DAG:   %[[y_extract:.*]] = bmodelica.tensor.extract %[[y_view]][%[[index]]]
            // CHECK-DAG:   %[[lhs:.*]] = bmodelica.equation_side %[[x_extract]]
            // CHECK-DAG:   %[[rhs:.*]] = bmodelica.equation_side %[[y_extract]]
            // CHECK:       bmodelica.equation_sides %[[lhs]], %[[rhs]]
        }
    }
}

// -----

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

bmodelica.function @Foo {
    bmodelica.variable @r : !bmodelica.variable<!bmodelica<record @R>, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>
}

// CHECK-LABEL: @callArgument

bmodelica.model @callArgument {
    bmodelica.variable @r : !bmodelica.variable<3x!bmodelica<record @R>>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @r : tensor<3x!bmodelica<record @R>>
            %1 = bmodelica.constant 0 : index
            %2 = bmodelica.tensor.extract %0[%1] : tensor<3x!bmodelica<record @R>>
            %3 = bmodelica.call @Foo(%2) : (!bmodelica<record @R>) -> !bmodelica.real
            %4 = bmodelica.constant #bmodelica<real 0.0>
            %5 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
            %6 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
            bmodelica.equation_sides %5, %6 : tuple<!bmodelica.real>, tuple<!bmodelica.real>

            // CHECK-DAG:   %[[index:.*]] = bmodelica.constant 0 : index
            // CHECK-DAG:   %[[x:.*]] = bmodelica.variable.get @r.x : tensor<3x!bmodelica.real>
            // CHECK-DAG:   %[[x_extract:.*]] = bmodelica.tensor.extract %[[x]][%[[index]]]
            // CHECK-DAG:   %[[y:.*]] = bmodelica.variable.get @r.y : tensor<3x!bmodelica.real>
            // CHECK-DAG:   %[[y_extract:.*]] = bmodelica.tensor.extract %[[y]][%[[index]]]
            // CHECK:       %[[call:.*]] = bmodelica.call @Foo(%[[x_extract]], %[[y_extract]]) : (!bmodelica.real, !bmodelica.real) -> !bmodelica.real
            // CHECK:       %[[lhs:.*]] = bmodelica.equation_side %[[call]]
            // CHECK:       bmodelica.equation_sides %[[lhs]], %{{.*}}
        }
    }
}

// -----

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

bmodelica.function @Foo {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @r : !bmodelica.variable<3x!bmodelica<record @R>, output>
}

// CHECK-LABEL: @callResult

bmodelica.model @callResult {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @x : !bmodelica.real
            %1 = bmodelica.variable.get @y : !bmodelica.real
            %2 = bmodelica.call @Foo(%0, %1) : (!bmodelica.real, !bmodelica.real) -> tensor<3x!bmodelica<record @R>>
            %3 = bmodelica.constant 0 : index
            %4 = bmodelica.tensor.extract %2[%3] : tensor<3x!bmodelica<record @R>>
            %5 = bmodelica.component_get %4, @x : !bmodelica<record @R> -> !bmodelica.real
            %6 = bmodelica.component_get %4, @y : !bmodelica<record @R> -> !bmodelica.real
            %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
            %8 = bmodelica.equation_side %6 : tuple<!bmodelica.real>
            bmodelica.equation_sides %7, %8 : tuple<!bmodelica.real>, tuple<!bmodelica.real>

            // CHECK-DAG:   %[[index:.*]] = bmodelica.constant 0 : index
            // CHECK-DAG:   %[[call:.*]]:2 = bmodelica.call @Foo(%{{.*}}, %{{.*}}) : (!bmodelica.real, !bmodelica.real) -> (tensor<3x!bmodelica.real>, tensor<3x!bmodelica.real>)
            // CHECK-DAG:   %[[x_extract:.*]] = bmodelica.tensor.extract %[[call]]#0[%[[index]]]
            // CHECK-DAG:   %[[y_extract:.*]] = bmodelica.tensor.extract %[[call]]#1[%[[index]]]
            // CHECK-DAG:   %[[lhs:.*]] = bmodelica.equation_side %[[x_extract]]
            // CHECK-DAG:   %[[rhs:.*]] = bmodelica.equation_side %[[y_extract]]
            // CHECK:       bmodelica.equation_sides %[[lhs]], %[[rhs]]
        }
    }
}

// -----

// COM: Component of an element of an array of records created from the
// COM: records.

bmodelica.record @R {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

// CHECK-LABEL: @extractFromElements

bmodelica.model @extractFromElements {
    bmodelica.variable @a : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.constant #bmodelica<real 1.0>
            %1 = bmodelica.constant #bmodelica<real 2.0>
            %2 = bmodelica.constant #bmodelica<real 3.0>
            %3 = bmodelica.constant #bmodelica<real 4.0>
            %4 = bmodelica.record_create %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica<record @R>
            %5 = bmodelica.record_create %2, %3 : !bmodelica.real, !bmodelica.real -> !bmodelica<record @R>
            %6 = bmodelica.tensor.from_elements %4, %5 : !bmodelica<record @R>, !bmodelica<record @R> -> tensor<2x!bmodelica<record @R>>
            %7 = bmodelica.constant 1 : index
            %8 = bmodelica.tensor.extract %6[%7] : tensor<2x!bmodelica<record @R>>
            %9 = bmodelica.component_get %8, @x : !bmodelica<record @R> -> !bmodelica.real
            %10 = bmodelica.variable.get @a : !bmodelica.real
            %11 = bmodelica.equation_side %10 : tuple<!bmodelica.real>
            %12 = bmodelica.equation_side %9 : tuple<!bmodelica.real>
            bmodelica.equation_sides %11, %12 : tuple<!bmodelica.real>, tuple<!bmodelica.real>

            // CHECK-DAG:   %[[index:.*]] = bmodelica.constant 1 : index
            // CHECK-DAG:   %[[x:.*]] = bmodelica.constant #bmodelica.dense_real<[1.000000e+00, 3.000000e+00]> : tensor<2x!bmodelica.real>
            // CHECK:       %[[extract:.*]] = bmodelica.tensor.extract %[[x]][%[[index]]]
            // CHECK:       %[[rhs:.*]] = bmodelica.equation_side %[[extract]]
        }
    }
}

// -----

// COM: Array component of an element of an array of records created from the
// COM: records.

bmodelica.record @S {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
}

// CHECK-LABEL: @arrayComponentOfExtract

bmodelica.model @arrayComponentOfExtract {
    bmodelica.variable @a : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @u : !bmodelica.variable<3x!bmodelica.real>
    bmodelica.variable @v : !bmodelica.variable<3x!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @u : tensor<3x!bmodelica.real>
            %1 = bmodelica.variable.get @v : tensor<3x!bmodelica.real>
            %2 = bmodelica.constant #bmodelica<real 1.0>
            %3 = bmodelica.record_create %0, %2 : tensor<3x!bmodelica.real>, !bmodelica.real -> !bmodelica<record @S>
            %4 = bmodelica.record_create %1, %2 : tensor<3x!bmodelica.real>, !bmodelica.real -> !bmodelica<record @S>
            %5 = bmodelica.tensor.from_elements %3, %4 : !bmodelica<record @S>, !bmodelica<record @S> -> tensor<2x!bmodelica<record @S>>
            %6 = bmodelica.constant 1 : index
            %7 = bmodelica.tensor.extract %5[%6] : tensor<2x!bmodelica<record @S>>
            %8 = bmodelica.component_get %7, @x : !bmodelica<record @S> -> tensor<3x!bmodelica.real>
            %9 = bmodelica.variable.get @a : tensor<3x!bmodelica.real>
            %10 = bmodelica.equation_side %9 : tuple<tensor<3x!bmodelica.real>>
            %11 = bmodelica.equation_side %8 : tuple<tensor<3x!bmodelica.real>>
            bmodelica.equation_sides %10, %11 : tuple<tensor<3x!bmodelica.real>>, tuple<tensor<3x!bmodelica.real>>

            // CHECK-DAG:   %[[zero:.*]] = bmodelica.constant 0 : index
            // CHECK-DAG:   %[[one:.*]] = bmodelica.constant 1 : index
            // CHECK-DAG:   %[[two:.*]] = bmodelica.constant 2 : index
            // CHECK-DAG:   %[[u:.*]] = bmodelica.variable.get @u
            // CHECK-DAG:   %[[v:.*]] = bmodelica.variable.get @v
            // CHECK-DAG:   %[[u0:.*]] = bmodelica.tensor.extract %[[u]][%[[zero]]]
            // CHECK-DAG:   %[[u1:.*]] = bmodelica.tensor.extract %[[u]][%[[one]]]
            // CHECK-DAG:   %[[u2:.*]] = bmodelica.tensor.extract %[[u]][%[[two]]]
            // CHECK-DAG:   %[[v0:.*]] = bmodelica.tensor.extract %[[v]][%[[zero]]]
            // CHECK-DAG:   %[[v1:.*]] = bmodelica.tensor.extract %[[v]][%[[one]]]
            // CHECK-DAG:   %[[v2:.*]] = bmodelica.tensor.extract %[[v]][%[[two]]]
            // CHECK:       %[[x:.*]] = bmodelica.tensor.from_elements %[[u0]], %[[u1]], %[[u2]], %[[v0]], %[[v1]], %[[v2]] : {{.*}} -> tensor<2x3x!bmodelica.real>
            // CHECK:       %[[view:.*]] = bmodelica.tensor.view %[[x]][%[[one]]] : tensor<2x3x!bmodelica.real>, index -> tensor<3x!bmodelica.real>
            // CHECK:       %[[rhs:.*]] = bmodelica.equation_side %[[view]]
            // CHECK-NOT:   record
        }
    }
}
