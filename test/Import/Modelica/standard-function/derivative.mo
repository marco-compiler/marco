// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// COM: The partial derivatives of functions refer to the derived functions, and
// COM: their calls have the outputs of the derived functions. The 'derivative'
// COM: and 'inverse' annotations are kept with the names as written.

// CHECK:       modelica.function @f attributes {annotation = {derivative = @df, inverse = {x = {"$args" = [@y], "$call" = @finv}}}}
// CHECK:       modelica.function @g der(@f, ["x"])
// CHECK-LABEL: modelica.model @M
// CHECK:       modelica.call @f(%{{.*}}) : (!modelica.real) -> !modelica.real
// CHECK:       modelica.call @g(%{{.*}}) : (!modelica.real) -> !modelica.real

package P
  function f
    input Real x;
    output Real y;
  algorithm
    y := x * x;
    annotation(derivative = df, inverse(x = finv(y)));
  end f;
  function df
    input Real x;
    input Real dx;
    output Real dy;
  algorithm
    dy := 2 * x * dx;
  end df;
  function finv
    input Real y;
    output Real x;
  algorithm
    x := sqrt(y);
  end finv;
  function g = der(f, x);
  model M
    Real a, b;
  equation
    a = f(time);
    b = g(time);
  end M;
end P;
