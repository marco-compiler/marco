// RUN: marco-opt %s --pantelides --verify-diagnostics

// COM: The second equation accesses only a parameter. Its time derivatives
// COM: don't access any unknown variable either, so the index reduction would
// COM: never end.

module {
  bmodelica.model @NoUnknowns der = [<@x, @der_x>] {
    bmodelica.variable @p : !bmodelica.variable<!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>

    %0 = bmodelica.equation_template inductions = [] {
      %1 = bmodelica.variable.get @der_x : !bmodelica.real
      %2 = bmodelica.constant #bmodelica<real 1.0> : !bmodelica.real
      %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
      %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
      bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // expected-error @+1 {{the equation doesn't depend on any unknown variable: the model is structurally singular}}
    %1 = bmodelica.equation_template inductions = [] {
      %1 = bmodelica.variable.get @p : !bmodelica.real
      %2 = bmodelica.time : !bmodelica.real
      %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
      %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
      bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
      bmodelica.equation_instance %0
      bmodelica.equation_instance %1
    }
  }
}
