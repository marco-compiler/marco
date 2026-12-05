// RUN: marco-opt %s --convert-modelica-to-bmodelica | FileCheck %s

// COM: The elements of the arrays of records within records are the elements of
// COM: the arrays of their components, and so are their dimensions. The
// COM: declaration equations of the variables of functions are their default
// COM: values.
// COM:
// COM: record C
// COM:   Real re;
// COM:   Real im;
// COM: end C;
// COM: record S
// COM:   C cs[2];
// COM: end S;
// COM: function f
// COM:   input S s;
// COM:   output Real y;
// COM: protected
// COM:   Real k = 2;
// COM: algorithm
// COM:   y := k * s.cs[2].im + size(s.cs, 1);
// COM: end f;

// CHECK:       bmodelica.record @S {
// CHECK-NEXT:      bmodelica.variable @cs.re : !bmodelica.variable<2x!bmodelica.real>
// CHECK-NEXT:      bmodelica.variable @cs.im : !bmodelica.variable<2x!bmodelica.real>
// CHECK-NEXT:  }

// CHECK:       bmodelica.function @f {
// CHECK:           bmodelica.variable @k : !bmodelica.variable<!bmodelica.real>
// CHECK-NEXT:      bmodelica.default @k {
// CHECK-NEXT:          %[[two:.*]] = bmodelica.constant #bmodelica<int 2>
// CHECK-NEXT:          bmodelica.yield %[[two]]
// CHECK-NEXT:      }
// CHECK-NEXT:      bmodelica.algorithm {
// CHECK:               %[[s:.*]] = bmodelica.variable.get @s
// CHECK-NEXT:          %[[index:.*]] = bmodelica.constant 1 : index
// CHECK-NEXT:          %[[im:.*]] = bmodelica.component_get %[[s]], @cs.im : !bmodelica<record @S> -> tensor<2x!bmodelica.real>
// CHECK-NEXT:          %{{.*}} = bmodelica.tensor.extract %[[im]][%[[index]]]
// CHECK:               %[[s:.*]] = bmodelica.variable.get @s
// CHECK-NEXT:          %[[re:.*]] = bmodelica.component_get %[[s]], @cs.re : !bmodelica<record @S> -> tensor<2x!bmodelica.real>
// CHECK-NEXT:          %[[dim:.*]] = bmodelica.constant 0 : index
// CHECK-NEXT:          %{{.*}} = bmodelica.size %[[re]], %[[dim]]

modelica.model @M {
    modelica.variable @s.cs.re : tensor<2x!modelica.real>
    modelica.variable @s.cs.im : tensor<2x!modelica.real>
    modelica.variable @y : !modelica.real
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @y : !modelica.real
            %1 = modelica.constant #modelica<int 0> : !modelica.int
            %2 = modelica.constant #modelica<int 1> : !modelica.int
            %3 = modelica.range %1 to %2 : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
            %4 = modelica.array_for (%arg0 in %3 : tensor<2x!modelica.int>) -> tensor<2x!modelica.object<@C>> {
                %7 = modelica.ref @s.cs.re : tensor<2x!modelica.real>
                %8 = modelica.subscript %7[%arg0] : (tensor<2x!modelica.real>, !modelica.int) -> !modelica.real
                %9 = modelica.ref @s.cs.im : tensor<2x!modelica.real>
                %10 = modelica.subscript %9[%arg0] : (tensor<2x!modelica.real>, !modelica.int) -> !modelica.real
                %11 = modelica.call @C.constructor(%8, %10) : (!modelica.real, !modelica.real) -> !modelica.object<@C>
                modelica.yield %11 : !modelica.object<@C>
            }
            %5 = modelica.call @S.constructor(%4) : (tensor<2x!modelica.object<@C>>) -> !modelica.object<@S>
            %6 = modelica.call @f(%5) : (!modelica.object<@S>) -> !modelica.real
            %lhs = modelica.equation_side %0 : tuple<!modelica.real>
            %rhs = modelica.equation_side %6 : tuple<!modelica.real>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
        }
    }
}
modelica.record @S constructor @S.constructor {
    modelica.variable @cs : tensor<2x!modelica.object<@C>>
}
modelica.record @C constructor @C.constructor {
    modelica.variable @re : !modelica.real
    modelica.variable @im : !modelica.real
}
modelica.function @C.constructor attributes {annotation = {Inline = true}} {
    modelica.variable input @re : !modelica.real
    modelica.variable input @im : !modelica.real
    modelica.variable output @result : !modelica.object<@C>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@C>
            %1 = modelica.member %0, @re : (!modelica.object<@C>) -> !modelica.real
            %2 = modelica.ref @re : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@C>
            %1 = modelica.member %0, @im : (!modelica.object<@C>) -> !modelica.real
            %2 = modelica.ref @im : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
    }
}
modelica.function @S.constructor attributes {annotation = {Inline = true}} {
    modelica.variable input @cs : tensor<2x!modelica.object<@C>>
    modelica.variable output @result : !modelica.object<@S>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@S>
            %1 = modelica.member %0, @cs : (!modelica.object<@S>) -> tensor<2x!modelica.object<@C>>
            %2 = modelica.ref @cs : tensor<2x!modelica.object<@C>>
            modelica.assignment_sides %1 = %2 : tensor<2x!modelica.object<@C>> = tensor<2x!modelica.object<@C>>
        }
    }
}
modelica.function @f {
    modelica.variable input @s : !modelica.object<@S>
    modelica.variable output @y : !modelica.real
    modelica.variable protected @k : !modelica.real {
        %0 = modelica.constant #modelica<int 2> : !modelica.int
        modelica.bind %0 : !modelica.int
    }
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.real
            %1 = modelica.ref @k : !modelica.real
            %2 = modelica.ref @s : !modelica.object<@S>
            %3 = modelica.member %2, @cs : (!modelica.object<@S>) -> tensor<2x!modelica.object<@C>>
            %4 = modelica.constant #modelica<int 1> : !modelica.int
            %5 = modelica.subscript %3[%4] : (tensor<2x!modelica.object<@C>>, !modelica.int) -> !modelica.object<@C>
            %6 = modelica.member %5, @im : (!modelica.object<@C>) -> !modelica.real
            %7 = modelica.mul %1, %6 : (!modelica.real, !modelica.real) -> !modelica.real
            %8 = modelica.ref @s : !modelica.object<@S>
            %9 = modelica.member %8, @cs : (!modelica.object<@S>) -> tensor<2x!modelica.object<@C>>
            %10 = modelica.constant #modelica<int 0> : !modelica.int
            %11 = modelica.size %9, %10 : (tensor<2x!modelica.object<@C>>, !modelica.int) -> !modelica.int
            %12 = modelica.add %7, %11 : (!modelica.real, !modelica.int) -> !modelica.real
            modelica.assignment_sides %0 = %12 : !modelica.real = !modelica.real
        }
    }
}
