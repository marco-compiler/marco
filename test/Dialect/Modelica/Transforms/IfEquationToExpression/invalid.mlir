// RUN: marco-opt %s --split-input-file --verify-diagnostics --modelica-if-equation-to-expression

// COM: The branches of the if-equations must have the same number of equations.

modelica.model @UnbalancedIfEquation {
  modelica.variable @x : !modelica.real
  modelica.equations {
    // expected-error @+1 {{the branches of an if-equation whose condition is not known at compile time must have the same number of equations}}
    modelica.if_equation {
      %0 = modelica.time : !modelica.real
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
      modelica.yield %2 : !modelica.bool
    } then {
      modelica.equation {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.constant #modelica<int 1> : !modelica.int
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
  }
}

// -----

// COM: The merged equations must have the same number of values on each side.

modelica.model @DifferentNumberOfValues {
  modelica.variable @x : !modelica.real
  modelica.variable @y : !modelica.real
  modelica.equations {
    // expected-error @+1 {{the equations of the branches of the if-equation have different numbers of values}}
    modelica.if_equation {
      %0 = modelica.time : !modelica.real
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
      modelica.yield %2 : !modelica.bool
    } then {
      modelica.equation {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.constant #modelica<int 1> : !modelica.int
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    } else {
      modelica.equation {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.ref @y : !modelica.real
        %2 = modelica.constant #modelica<int 1> : !modelica.int
        %lhs = modelica.equation_side %0, %1 : tuple<!modelica.real, !modelica.real>
        %rhs = modelica.equation_side %2, %2 : tuple<!modelica.int, !modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real, !modelica.real>, tuple<!modelica.int, !modelica.int>
      }
    }
  }
}

// -----

// COM: The for-equations within the branches can't be merged.

modelica.model @ForEquationInBranch {
  modelica.variable @x : tensor<2x!modelica.real>
  modelica.equations {
    modelica.if_equation {
      %0 = modelica.time : !modelica.real
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
      modelica.yield %2 : !modelica.bool
    } then {
      // expected-error @+1 {{for-equations within if-equations whose condition is not known at compile time are not supported}}
      modelica.for_equation %i : !modelica.int in {
        %0 = modelica.constant #modelica<array [0, 1]> : tensor<2x!modelica.int>
        modelica.yield %0 : tensor<2x!modelica.int>
      } do {
      }
    }
  }
}
