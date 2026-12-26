// RUN: marco-opt %s --pure-function-inlining | FileCheck %s

// COM: The call to @g within @f is inlined before @f is inlined into the
// COM: model, also if the model comes first.

// CHECK-LABEL: @M
// CHECK:       bmodelica.equation {
// CHECK-NEXT:      %[[a:.*]] = bmodelica.variable.get @a
// CHECK-NEXT:      %[[mul:.*]] = bmodelica.mul %[[a]], %[[a]]
// CHECK-NEXT:      %[[b:.*]] = bmodelica.variable.get @b
// CHECK-NEXT:      %[[lhs:.*]] = bmodelica.equation_side %[[mul]]
// CHECK-NEXT:      %[[rhs:.*]] = bmodelica.equation_side %[[b]]
// CHECK-NEXT:      bmodelica.equation_sides %[[lhs]], %[[rhs]]
// CHECK-NEXT:  }

bmodelica.model @M {
    bmodelica.variable @a : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @b : !bmodelica.variable<!bmodelica.real>

    bmodelica.dynamic {
        bmodelica.equation {
            %0 = bmodelica.variable.get @a : !bmodelica.real
            %1 = bmodelica.call @f(%0) : (!bmodelica.real) -> !bmodelica.real
            %2 = bmodelica.variable.get @b : !bmodelica.real
            %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
            %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
            bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
        }
    }
}

bmodelica.function @g attributes {inline = true} {
    bmodelica.variable @u : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @v : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @u : !bmodelica.real
        %1 = bmodelica.mul %0, %0 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @v, %1 : !bmodelica.real
    }
}

bmodelica.function @f attributes {inline = true} {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.call @g(%0) : (!bmodelica.real) -> !bmodelica.real
        bmodelica.variable.set @y, %1 : !bmodelica.real
    }
}
