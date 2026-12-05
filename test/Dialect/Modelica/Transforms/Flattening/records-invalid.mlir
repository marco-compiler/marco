// RUN: marco-opt %s --modelica-flattening --verify-diagnostics

// COM: The records of an equation must have the same elements.

modelica.model @M {
    modelica.instance @r1 : !modelica.object<@R1> {
        modelica.variable @a : !modelica.real
    }
    modelica.instance @r2 : !modelica.object<@R2> {
        modelica.variable @a : !modelica.real
        modelica.variable @b : !modelica.real
    }
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @r1 : !modelica.object<@R1>
            %1 = modelica.ref @r2 : !modelica.object<@R2>
            %lhs = modelica.equation_side %0 : tuple<!modelica.object<@R1>>
            %rhs = modelica.equation_side %1 : tuple<!modelica.object<@R2>>
            // expected-error @+1 {{the records 'R1' and 'R2' have different elements: the record 'R1' has no element 'b'}}
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.object<@R1>>, tuple<!modelica.object<@R2>>
        }
    }
}

modelica.record @R1 constructor @R1.constructor {
    modelica.variable @a : !modelica.real
}

modelica.record @R2 constructor @R2.constructor {
    modelica.variable @a : !modelica.real
    modelica.variable @b : !modelica.real
}
