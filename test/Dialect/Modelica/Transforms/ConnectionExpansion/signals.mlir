// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Connections of connectors of simple types.
// COM:
// COM: connector RealInput = input Real;
// COM: connector RealOutput = output Real;
// COM: model Gain
// COM:   RealInput u;
// COM:   RealOutput y;
// COM: equation
// COM:   y = 2 * u;
// COM: end Gain;
// COM: model Signals
// COM:   Gain g1, g2;
// COM: equation
// COM:   connect(g1.y, g2.u);
// COM: end Signals;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK:           modelica.equations {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[g2:.*]] = modelica.ref @g2
// CHECK-NEXT:              %[[u:.*]] = modelica.member %[[g2]], @u
// CHECK-NEXT:              %[[g1:.*]] = modelica.ref @g1
// CHECK-NEXT:              %[[y:.*]] = modelica.member %[[g1]], @y
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[u]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[y]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @Signals {
    modelica.instance @g1 : !modelica.object<@Gain> {
      modelica.variable input @u : !modelica.real
      modelica.variable output @y : !modelica.real
    }
    modelica.instance @g2 : !modelica.object<@Gain> {
      modelica.variable input @u : !modelica.real
      modelica.variable output @y : !modelica.real
    }
    modelica.equations {
      modelica.connect {
        %0 = modelica.ref @g1 : !modelica.object<@Gain>
        %1 = modelica.member %0, @y : (!modelica.object<@Gain>) -> !modelica.real
        %2 = modelica.ref @g2 : !modelica.object<@Gain>
        %3 = modelica.member %2, @u : (!modelica.object<@Gain>) -> !modelica.real
        modelica.yield %1, %3 : !modelica.real, !modelica.real
      }
      modelica.equation {
        %0 = modelica.ref @g1 : !modelica.object<@Gain>
        %1 = modelica.member %0, @y : (!modelica.object<@Gain>) -> !modelica.real
        %2 = modelica.constant #modelica<int 2> : !modelica.int
        %3 = modelica.ref @g1 : !modelica.object<@Gain>
        %4 = modelica.member %3, @u : (!modelica.object<@Gain>) -> !modelica.real
        %5 = modelica.mul %2, %4 : (!modelica.int, !modelica.real) -> !modelica.real
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %5 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
      modelica.equation {
        %0 = modelica.ref @g2 : !modelica.object<@Gain>
        %1 = modelica.member %0, @y : (!modelica.object<@Gain>) -> !modelica.real
        %2 = modelica.constant #modelica<int 2> : !modelica.int
        %3 = modelica.ref @g2 : !modelica.object<@Gain>
        %4 = modelica.member %3, @u : (!modelica.object<@Gain>) -> !modelica.real
        %5 = modelica.mul %2, %4 : (!modelica.int, !modelica.real) -> !modelica.real
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %5 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
    }
  }
}
