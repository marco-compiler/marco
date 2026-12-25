// RUN: marco-opt %s --pantelides --verify-diagnostics

// COM: The constraint on the state x must be differentiated, but the external
// COM: function has no derivative.

module {
  bmodelica.function @f {
    bmodelica.variable @u : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @v : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
      %0 = bmodelica.variable.get @u : !bmodelica.real
      // expected-error @+1 {{Can't get derivative}}
      %1 = bmodelica.external_call @f(%0) : (!bmodelica.real) -> !bmodelica.real
      bmodelica.variable.set @v, %1 : !bmodelica.real
    }
  }

  bmodelica.model @NonDifferentiable der = [<@x, @der_x>] {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>

    %0 = bmodelica.equation_template inductions = [] {
      %1 = bmodelica.variable.get @der_x : !bmodelica.real
      %2 = bmodelica.variable.get @y : !bmodelica.real
      %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
      %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
      bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    // expected-error @+1 {{the time derivative of the equation can't be computed}}
    %1 = bmodelica.equation_template inductions = [] {
      %1 = bmodelica.constant #bmodelica<real 1.0> : !bmodelica.real
      %2 = bmodelica.variable.get @x : !bmodelica.real
      %3 = bmodelica.time : !bmodelica.real
      %4 = bmodelica.sub %3, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
      // expected-error @+1 {{Can't create callee derivative}}
      %5 = bmodelica.call @f(%4) : (!bmodelica.real) -> !bmodelica.real
      %6 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
      %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
      bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.dynamic {
      bmodelica.equation_instance %0
      bmodelica.equation_instance %1
    }
  }
}
