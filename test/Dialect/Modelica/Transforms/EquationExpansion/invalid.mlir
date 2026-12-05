// RUN: marco-opt %s --split-input-file --verify-diagnostics --modelica-equation-expansion

// COM: The iteration ranges of the for-equations must be known at compile time.

modelica.model @NonConstantRange {
  modelica.variable @n : !modelica.int
  modelica.variable @x : tensor<3x!modelica.real>
  modelica.equations {
    // expected-error @+1 {{the iteration range of the for-equation must be known at compile time}}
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

// COM: The iteration ranges deduced from the usages of the induction variables
// COM: are not supported.

modelica.model @ImplicitRange {
  modelica.variable @x : tensor<3x!modelica.real>
  modelica.equations {
    // expected-error @+1 {{for-equations with implicit iteration range are not supported}}
    modelica.for_equation %i : !modelica.int implicit do {
      modelica.equation {
        %0 = modelica.ref @x : tensor<3x!modelica.real>
        %1 = modelica.subscript %0[%i] : (tensor<3x!modelica.real>, !modelica.int) -> !modelica.real
        %2 = modelica.constant #modelica<int 0> : !modelica.int
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %2 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
  }
}

// -----

// COM: The step of the iteration range can't be zero.

modelica.model @ZeroStep {
  modelica.variable parameter @s : !modelica.int
  modelica.variable @x : tensor<3x!modelica.real>
  modelica.equations {
    // expected-error @+1 {{the step of a range can't be zero}}
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      %1 = modelica.constant #modelica<int 3> : !modelica.int
      %2 = modelica.constant #modelica<int 0> : !modelica.int
      %3 = modelica.range %0 to %1 step %2 : (!modelica.int, !modelica.int, !modelica.int) -> tensor<?x!modelica.int>
      modelica.yield %3 : tensor<?x!modelica.int>
    } do {
    }
  }
}
