// RUN: marco-opt %s --split-input-file --verify-diagnostics --convert-modelica-to-bmodelica

// COM: Constructs without a counterpart in Base Modelica are reported.

modelica.model @WhenEquation {
  modelica.variable @x : !modelica.real
  modelica.equations {
    // expected-error @+1 {{when-equations are not supported yet}}
    modelica.when_equation {
      %0 = modelica.initial : !modelica.bool
      modelica.yield %0 : !modelica.bool
    } then {
    }
  }
}

// -----

// COM: String variables are dropped, and their usages are reported.

modelica.model @StringVariable {
  modelica.variable parameter @s : !modelica.string
  modelica.variable @n : !modelica.int
  modelica.equations {
    modelica.equation {
      %n = modelica.ref @n : !modelica.int
      // expected-error @+1 {{String values are not supported}}
      %s = modelica.ref @s : !modelica.string
      %0 = modelica.call @Strings.length(%s) : (!modelica.string) -> !modelica.int
      %lhs = modelica.equation_side %n : tuple<!modelica.int>
      %rhs = modelica.equation_side %0 : tuple<!modelica.int>
      modelica.equation_sides %lhs, %rhs : tuple<!modelica.int>, tuple<!modelica.int>
    }
  }
}

// -----

// COM: The if-equations are replaced by equations before the conversion.

modelica.model @IfEquation {
  modelica.variable @x : !modelica.real
  modelica.equations {
    // expected-error @+1 {{the if-equations must be replaced by equations before the conversion to Base Modelica}}
    modelica.if_equation {
      %0 = modelica.time : !modelica.real
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
      modelica.yield %2 : !modelica.bool
    } then {
    }
  }
}

// -----

// COM: The for-equations are expanded before the conversion.

modelica.model @UnexpandedForEquation {
  modelica.variable @n : !modelica.int
  modelica.variable @x : tensor<3x!modelica.real>
  modelica.equations {
    // expected-error @+1 {{the for-equations must be expanded before the conversion to Base Modelica}}
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      %n = modelica.ref @n : !modelica.int
      %1 = modelica.range %0 to %n : (!modelica.int, !modelica.int) -> tensor<?x!modelica.int>
      modelica.yield %1 : tensor<?x!modelica.int>
    } do {
    }
  }
}

// -----

// COM: The step of the range of a for-statement can't be zero.

modelica.function @ZeroStep {
  modelica.variable output @y : !modelica.int
  modelica.algorithm {
    // expected-error @+1 {{the step of a range can't be zero}}
    modelica.for %i : !modelica.int in {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      %1 = modelica.constant #modelica<int 3> : !modelica.int
      %2 = modelica.constant #modelica<int 0> : !modelica.int
      %3 = modelica.range %0 to %1 step %2 : (!modelica.int, !modelica.int, !modelica.int) -> tensor<?x!modelica.int>
      modelica.yield %3 : tensor<?x!modelica.int>
    } do {
    }
  }
}
