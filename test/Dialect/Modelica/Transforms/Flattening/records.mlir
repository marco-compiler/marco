// RUN: marco-opt %s --modelica-flattening | FileCheck %s

// COM: The equations between records become the equations between their
// COM: elements, and the instances of records used as values are replaced by
// COM: the values built by the constructors of the records from the flattened
// COM: variables. The elements of the other record values, such as the results
// COM: of function calls, are kept.
// COM:
// COM: record C
// COM:   Real re;
// COM:   Real im;
// COM: end C;
// COM: function conj
// COM:   input C x;
// COM:   output C y;
// COM: algorithm
// COM:   y := C(x.re, -x.im);
// COM: end conj;
// COM: model M
// COM:   C a;
// COM:   C b;
// COM: equation
// COM:   a = C(time, 1);
// COM:   b = conj(a);
// COM: end M;

// CHECK:       modelica.model @M {
// CHECK-NEXT:      modelica.variable @a.re : !modelica.real
// CHECK-NEXT:      modelica.variable @a.im : !modelica.real
// CHECK-NEXT:      modelica.variable @b.re : !modelica.real
// CHECK-NEXT:      modelica.variable @b.im : !modelica.real
// CHECK-NEXT:      modelica.equations {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[time:.*]] = modelica.time
// CHECK-NEXT:              %[[one:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[c:.*]] = modelica.call @C.constructor(%[[time]], %[[one]])
// CHECK-NEXT:              %[[a_re:.*]] = modelica.ref @a.re
// CHECK-NEXT:              %[[c_re:.*]] = modelica.member %[[c]], @re
// CHECK-NEXT:              %[[a_im:.*]] = modelica.ref @a.im
// CHECK-NEXT:              %[[c_im:.*]] = modelica.member %[[c]], @im
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[a_re]], %[[a_im]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[c_re]], %[[c_im]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[a_re:.*]] = modelica.ref @a.re
// CHECK-NEXT:              %[[a_im:.*]] = modelica.ref @a.im
// CHECK-NEXT:              %[[a:.*]] = modelica.call @C.constructor(%[[a_re]], %[[a_im]])
// CHECK-NEXT:              %[[conj:.*]] = modelica.call @conj(%[[a]])
// CHECK-NEXT:              %[[b_re:.*]] = modelica.ref @b.re
// CHECK-NEXT:              %[[conj_re:.*]] = modelica.member %[[conj]], @re
// CHECK-NEXT:              %[[b_im:.*]] = modelica.ref @b.im
// CHECK-NEXT:              %[[conj_im:.*]] = modelica.member %[[conj]], @im
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[b_re]], %[[b_im]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[conj_re]], %[[conj_im]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:  }

modelica.model @M {
    modelica.instance @a : !modelica.object<@C> {
        modelica.variable @re : !modelica.real
        modelica.variable @im : !modelica.real
    }
    modelica.instance @b : !modelica.object<@C> {
        modelica.variable @re : !modelica.real
        modelica.variable @im : !modelica.real
    }
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @a : !modelica.object<@C>
            %1 = modelica.time : !modelica.real
            %2 = modelica.constant #modelica<int 1> : !modelica.int
            %3 = modelica.call @C.constructor(%1, %2) : (!modelica.real, !modelica.int) -> !modelica.object<@C>
            %lhs = modelica.equation_side %0 : tuple<!modelica.object<@C>>
            %rhs = modelica.equation_side %3 : tuple<!modelica.object<@C>>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.object<@C>>, tuple<!modelica.object<@C>>
        }
        modelica.equation {
            %0 = modelica.ref @b : !modelica.object<@C>
            %1 = modelica.ref @a : !modelica.object<@C>
            %2 = modelica.call @conj(%1) : (!modelica.object<@C>) -> !modelica.object<@C>
            %lhs = modelica.equation_side %0 : tuple<!modelica.object<@C>>
            %rhs = modelica.equation_side %2 : tuple<!modelica.object<@C>>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.object<@C>>, tuple<!modelica.object<@C>>
        }
    }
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
modelica.function @conj {
    modelica.variable input @x : !modelica.object<@C>
    modelica.variable output @y : !modelica.object<@C>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.object<@C>
            %1 = modelica.ref @x : !modelica.object<@C>
            %2 = modelica.member %1, @re : (!modelica.object<@C>) -> !modelica.real
            %3 = modelica.ref @x : !modelica.object<@C>
            %4 = modelica.member %3, @im : (!modelica.object<@C>) -> !modelica.real
            %5 = modelica.neg %4 : (!modelica.real) -> !modelica.real
            %6 = modelica.call @C.constructor(%2, %5) : (!modelica.real, !modelica.real) -> !modelica.object<@C>
            modelica.assignment_sides %0 = %6 : !modelica.object<@C> = !modelica.object<@C>
        }
    }
}
