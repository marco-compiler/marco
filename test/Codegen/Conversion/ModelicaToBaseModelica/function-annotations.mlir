// RUN: marco-opt %s --convert-modelica-to-bmodelica | FileCheck %s

// COM: The 'derivative' and 'inverse' annotations become attributes of the
// COM: functions, the arguments of the inverses being identified by their
// COM: positions among the inputs followed by the outputs. The partial
// COM: derivatives of functions become 'bmodelica.der_function' operations.

// CHECK-DAG: bmodelica.function @P.f attributes {derivative = #bmodelica<func_der "P.df", 1>, inverse = #bmodelica.inverse<0: P.finv(1)>}
// CHECK-DAG: bmodelica.function @P.df {
// CHECK-DAG: bmodelica.function @P.finv {
// CHECK-DAG: bmodelica.der_function @P.g {derivedFunction = @P.f, independentVars = ["x"]}

module {
  modelica.function @P.f attributes {annotation = {derivative = @P.df, inverse = {x = {"$args" = [@y], "$call" = @P.finv}}}} {
    modelica.variable input @x : !modelica.real
    modelica.variable output @y : !modelica.real
    modelica.algorithm {
      modelica.assignment {
        %0 = modelica.ref @y : !modelica.real
        %1 = modelica.ref @x : !modelica.real
        %2 = modelica.ref @x : !modelica.real
        %3 = modelica.mul %1, %2 : (!modelica.real, !modelica.real) -> !modelica.real
        modelica.assignment_sides %0 = %3 : !modelica.real = !modelica.real
      }
    }
  }
  modelica.function @P.df {
    modelica.variable input @x : !modelica.real
    modelica.variable input @dx : !modelica.real
    modelica.variable output @dy : !modelica.real
    modelica.algorithm {
      modelica.assignment {
        %0 = modelica.ref @dy : !modelica.real
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.ref @x : !modelica.real
        %3 = modelica.mul %1, %2 : (!modelica.int, !modelica.real) -> !modelica.real
        %4 = modelica.ref @dx : !modelica.real
        %5 = modelica.mul %3, %4 : (!modelica.real, !modelica.real) -> !modelica.real
        modelica.assignment_sides %0 = %5 : !modelica.real = !modelica.real
      }
    }
  }
  modelica.function @P.finv {
    modelica.variable input @y : !modelica.real
    modelica.variable output @x : !modelica.real
    modelica.algorithm {
      modelica.assignment {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.ref @y : !modelica.real
        %2 = modelica.sqrt %1 : (!modelica.real) -> !modelica.real
        modelica.assignment_sides %0 = %2 : !modelica.real = !modelica.real
      }
    }
  }
  modelica.function @P.g der(@P.f, ["x"]) {
  }
}
