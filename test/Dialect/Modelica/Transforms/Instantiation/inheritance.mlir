// RUN: marco-opt %s --modelica-instantiation=model=M | FileCheck %s

// COM: Inheritance and merging of modifications: the modifications of the
// COM: extends-clause override the ones of the base class, which override the
// COM: ones of the short class definitions.
// COM:
// COM: type Voltage = Real(unit = "V", nominal = 10);
// COM: model Base
// COM:   parameter Real k = 1;
// COM:   Voltage v(start = 2);
// COM:   Real x;
// COM: equation
// COM:   x = k * v;
// COM: end Base;
// COM: model M
// COM:   extends Base(k = 2, v(nominal = 5));
// COM:   Real y[2](each start = 3);
// COM: equation
// COM:   y = {x, v};
// COM: end M;

// CHECK-NOT: modelica.class
// CHECK:       modelica.model @M {
// CHECK:           modelica.variable parameter @k : !modelica.real {
// CHECK-NEXT:          %[[k:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          modelica.bind %[[k]]
// CHECK:           modelica.variable @v : !modelica.real {
// CHECK-NEXT:          modelica.modify @nominal {
// CHECK-NEXT:              %[[nominal:.*]] = modelica.constant #modelica<int 5>
// CHECK-NEXT:              modelica.bind %[[nominal]]
// CHECK:               modelica.modify @start {
// CHECK-NEXT:              %[[start:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              modelica.bind %[[start]]
// CHECK:               modelica.modify @unit {
// CHECK-NEXT:              %[[unit:.*]] = modelica.constant #modelica<string "V">
// CHECK-NEXT:              modelica.bind %[[unit]]
// CHECK:           modelica.variable @x : !modelica.real
// CHECK:           modelica.variable @y : tensor<2x!modelica.real> {
// CHECK-NEXT:          modelica.modify each @start {
// CHECK:           modelica.equations {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[x:.*]] = modelica.ref @x : !modelica.real
// CHECK-NEXT:              %[[k:.*]] = modelica.ref @k : !modelica.real
// CHECK-NEXT:              %[[v:.*]] = modelica.ref @v : !modelica.real
// CHECK-NEXT:              %[[mul:.*]] = modelica.mul %[[k]], %[[v]]
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[x]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[mul]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK:               modelica.equation {
// CHECK:                   modelica.ref @y : tensor<2x!modelica.real>

module {
  modelica.type short @Voltage {
    modelica.extends @Real {
      modelica.modify @unit {
        %0 = modelica.constant #modelica<string "V"> : !modelica.string
        modelica.bind %0 : !modelica.string
      }
      modelica.modify @nominal {
        %0 = modelica.constant #modelica<int 10> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
    }
  }
  modelica.model @Base {
    modelica.component parameter @k : @Real -> !modelica.real {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      modelica.bind %0 : !modelica.int
    }
    modelica.component @v : @Voltage -> !modelica.real {
      modelica.modify @start {
        %0 = modelica.constant #modelica<int 2> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
    }
    modelica.component @x : @Real -> !modelica.real
    modelica.equations {
      modelica.equation {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.ref @k : !modelica.real
        %2 = modelica.ref @v : !modelica.real
        %3 = modelica.mul %1, %2 : (!modelica.real, !modelica.real) -> !modelica.real
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %3 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
    }
  }
  modelica.model @M {
    modelica.extends @Base {
      modelica.modify @k {
        %0 = modelica.constant #modelica<int 2> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
      modelica.modify @v {
        modelica.modify @nominal {
          %0 = modelica.constant #modelica<int 5> : !modelica.int
          modelica.bind %0 : !modelica.int
        }
      }
    }
    modelica.component @y : @Real -> tensor<2x!modelica.real> {
      modelica.modify each @start {
        %0 = modelica.constant #modelica<int 3> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
    } dims [2]
    modelica.equations {
      modelica.equation {
        %0 = modelica.ref @y : tensor<2x!modelica.real>
        %1 = modelica.ref @x : !modelica.real
        %2 = modelica.ref @v : !modelica.real
        %3 = modelica.array %1, %2 : (!modelica.real, !modelica.real) -> tensor<2x!modelica.real>
        %lhs = modelica.equation_side %0 : tuple<tensor<2x!modelica.real>>
        %rhs = modelica.equation_side %3 : tuple<tensor<2x!modelica.real>>
        modelica.equation_sides %lhs, %rhs : tuple<tensor<2x!modelica.real>>, tuple<tensor<2x!modelica.real>>
      }
    }
  }
}
