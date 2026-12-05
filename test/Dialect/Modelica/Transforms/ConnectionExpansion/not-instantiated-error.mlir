// RUN: marco-opt %s --modelica-connection-expansion --verify-diagnostics

// COM: The connections of class definitions can't be expanded.

module {
  // expected-error@+1 {{the model must be instantiated before expanding its connections}}
  modelica.model @Circuit {
    modelica.component @a : @Real -> !modelica.real
    modelica.component @b : @Real -> !modelica.real
    modelica.equations {
      modelica.connect {
        %0 = modelica.ref @a : !modelica.real
        %1 = modelica.ref @b : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
    }
  }
}
