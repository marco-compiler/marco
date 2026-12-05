// RUN: marco-opt %s --modelica-instantiation=model=P.M | FileCheck %s

// COM: The functions referenced by the 'derivative' and 'inverse' annotations,
// COM: and the ones derived by the partial derivatives, are instantiated and
// COM: referred to by their absolute names, also if never called.

// CHECK-DAG: modelica.function @P.f attributes {annotation = {derivative = @P.df, inverse = {x = {"$args" = [@y], "$call" = @P.finv}}}}
// CHECK-DAG: modelica.function @P.df {
// CHECK-DAG: modelica.function @P.finv {
// CHECK-DAG: modelica.function @P.g der(@P.f, ["x"]) {

// COM: package P
// COM:   function f
// COM:     input Real x;
// COM:     output Real y;
// COM:   algorithm
// COM:     y := x * x;
// COM:     annotation(derivative = df, inverse(x = finv(y)));
// COM:   end f;
// COM:
// COM:   function df
// COM:     input Real x;
// COM:     input Real dx;
// COM:     output Real dy;
// COM:   algorithm
// COM:     dy := 2 * x * dx;
// COM:   end df;
// COM:
// COM:   function finv
// COM:     input Real y;
// COM:     output Real x;
// COM:   algorithm
// COM:     x := sqrt(y);
// COM:   end finv;
// COM:
// COM:   function g = der(f, x);
// COM:
// COM:   model M
// COM:     Real a, b;
// COM:   equation
// COM:     a = f(time);
// COM:     b = g(time);
// COM:   end M;
// COM: end P;

module {
  modelica.package @P {
    modelica.function @f attributes {annotation = {derivative = @df, inverse = {x = {"$args" = [@y], "$call" = @finv}}}} {
      modelica.component input @x : @Real -> !modelica.real
      modelica.component output @y : @Real -> !modelica.real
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
    modelica.function @df {
      modelica.component input @x : @Real -> !modelica.real
      modelica.component input @dx : @Real -> !modelica.real
      modelica.component output @dy : @Real -> !modelica.real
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
    modelica.function @finv {
      modelica.component input @y : @Real -> !modelica.real
      modelica.component output @x : @Real -> !modelica.real
      modelica.algorithm {
        modelica.assignment {
          %0 = modelica.ref @x : !modelica.real
          %1 = modelica.ref @y : !modelica.real
          %2 = modelica.sqrt %1 : (!modelica.real) -> !modelica.real
          modelica.assignment_sides %0 = %2 : !modelica.real = !modelica.real
        }
      }
    }
    modelica.function @g der(@f, ["x"]) {
    }
    modelica.model @M {
      modelica.component @a : @Real -> !modelica.real
      modelica.component @b : @Real -> !modelica.real
      modelica.equations {
        modelica.equation {
          %0 = modelica.ref @a : !modelica.real
          %1 = modelica.time : !modelica.real
          %2 = modelica.call @f(%1) : (!modelica.real) -> !modelica.real
          %3 = modelica.equation_side %0 : tuple<!modelica.real>
          %4 = modelica.equation_side %2 : tuple<!modelica.real>
          modelica.equation_sides %3, %4 : tuple<!modelica.real>, tuple<!modelica.real>
        }
        modelica.equation {
          %0 = modelica.ref @b : !modelica.real
          %1 = modelica.time : !modelica.real
          %2 = modelica.call @g(%1) : (!modelica.real) -> !modelica.real
          %3 = modelica.equation_side %0 : tuple<!modelica.real>
          %4 = modelica.equation_side %2 : tuple<!modelica.real>
          modelica.equation_sides %3, %4 : tuple<!modelica.real>, tuple<!modelica.real>
        }
      }
    }
  }
}
