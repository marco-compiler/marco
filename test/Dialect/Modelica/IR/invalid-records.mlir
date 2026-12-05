// RUN: marco-opt %s --split-input-file --verify-diagnostics

// COM: The records of the sides of an equation must have the same elements.

modelica.record @R1 constructor @R1.constructor {
    modelica.variable @a : !modelica.real
}

modelica.record @R2 constructor @R2.constructor {
    modelica.variable @a : !modelica.real
    modelica.variable @b : !modelica.real
}

modelica.function @f {
    modelica.variable input @x : !modelica.object<@R1>
    modelica.variable output @y : !modelica.object<@R2>
}

modelica.model @M {
    modelica.instance @r1 : !modelica.object<@R1> {
        modelica.variable @a : !modelica.real
    }
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @r1 : !modelica.object<@R1>
            %1 = modelica.call @f(%0) : (!modelica.object<@R1>) -> !modelica.object<@R2>
            %lhs = modelica.equation_side %0 : tuple<!modelica.object<@R1>>
            %rhs = modelica.equation_side %1 : tuple<!modelica.object<@R2>>
            // expected-error @+1 {{the records 'R1' and 'R2' have different elements: the record 'R1' has no element 'b'}}
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.object<@R1>>, tuple<!modelica.object<@R2>>
        }
    }
}

// -----

// COM: The record of the assigned value must have the elements of the record of
// COM: the destination.

modelica.record @R1 constructor @R1.constructor {
    modelica.variable @a : !modelica.real
}

modelica.record @R2 constructor @R2.constructor {
    modelica.variable @a : !modelica.real
    modelica.variable @b : !modelica.real
}

modelica.function @f {
    modelica.variable input @x : !modelica.object<@R1>
    modelica.variable output @y : !modelica.object<@R2>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.object<@R2>
            %1 = modelica.ref @x : !modelica.object<@R1>
            // expected-error @+1 {{the record 'R1' has no element 'b'}}
            modelica.assignment_sides %0 = %1 : !modelica.object<@R2> = !modelica.object<@R1>
        }
    }
}

// -----

// COM: The record of the value of a declaration equation must have the elements
// COM: of the record of the variable.

modelica.record @R1 constructor @R1.constructor {
    modelica.variable @a : !modelica.real
}

modelica.record @R2 constructor @R2.constructor {
    modelica.variable @a : !modelica.real
    modelica.variable @b : !modelica.real
}

modelica.function @f {
    modelica.variable input @x : !modelica.object<@R1>
    modelica.variable output @y : !modelica.object<@R2> {
        %0 = modelica.ref @x : !modelica.object<@R1>
        // expected-error @+1 {{the record 'R1' has no element 'b'}}
        modelica.bind %0 : !modelica.object<@R1>
    }
}

// -----

// COM: Records with more elements can be assigned to records with less
// COM: elements, and the records are compared only once instantiated.

modelica.record @R1 constructor @R1.constructor {
    modelica.variable @a : !modelica.real
}

modelica.record @R2 constructor @R2.constructor {
    modelica.variable @a : !modelica.real
    modelica.variable @b : !modelica.real
}

modelica.record @C1 {
    modelica.component @a : @Real -> !modelica.real
}

modelica.record @C2 {
    modelica.component @b : @Real -> !modelica.real
}

modelica.function @f {
    modelica.variable input @x : !modelica.object<@R2>
    modelica.variable input @u : !modelica.object<@C1>
    modelica.variable output @y : !modelica.object<@R1>
    modelica.variable output @v : !modelica.object<@C2>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.object<@R1>
            %1 = modelica.ref @x : !modelica.object<@R2>
            modelica.assignment_sides %0 = %1 : !modelica.object<@R1> = !modelica.object<@R2>
        }
        modelica.assignment {
            %0 = modelica.ref @v : !modelica.object<@C2>
            %1 = modelica.ref @u : !modelica.object<@C1>
            modelica.assignment_sides %0 = %1 : !modelica.object<@C2> = !modelica.object<@C1>
        }
    }
}
