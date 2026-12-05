// RUN: marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Cycle of three connections: the potential variables are equated by two
// COM: equations, without redundancy, and the flow variables are summed by a
// COM: single equation.
// COM:
// COM: connector Pin
// COM:   Real v;
// COM:   flow Real i;
// COM: end Pin;
// COM: model C
// COM:   Pin p;
// COM: end C;
// COM: model Cycle
// COM:   C a, b, c;
// COM: equation
// COM:   connect(a.p, b.p);
// COM:   connect(b.p, c.p);
// COM:   connect(c.p, a.p);
// COM: end Cycle;

// CHECK-NOT:   modelica.connect
// CHECK:           modelica.equations {
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equations {

// COM: Potential variables, equated to the ones of the representative a.p.
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:              %[[bp:.*]] = modelica.member %[[b]], @p
// CHECK-NEXT:              %[[bv:.*]] = modelica.member %[[bp]], @v
// CHECK-NEXT:              %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:              %[[ap:.*]] = modelica.member %[[a]], @p
// CHECK-NEXT:              %[[av:.*]] = modelica.member %[[ap]], @v
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[bv]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[av]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[cp:.*]] = modelica.member %[[c]], @p
// CHECK-NEXT:              %[[cv:.*]] = modelica.member %[[cp]], @v
// CHECK-NEXT:              %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:              %[[ap:.*]] = modelica.member %[[a]], @p
// CHECK-NEXT:              %[[av:.*]] = modelica.member %[[ap]], @v
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[cv]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[av]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }

// COM: Flow variables.
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:              %[[ap:.*]] = modelica.member %[[a]], @p
// CHECK-NEXT:              %[[ai:.*]] = modelica.member %[[ap]], @i
// CHECK-NEXT:              %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:              %[[bp:.*]] = modelica.member %[[b]], @p
// CHECK-NEXT:              %[[bi:.*]] = modelica.member %[[bp]], @i
// CHECK-NEXT:              %[[sum:.*]] = modelica.add %[[ai]], %[[bi]]
// CHECK-NEXT:              %[[c:.*]] = modelica.ref @c
// CHECK-NEXT:              %[[cp:.*]] = modelica.member %[[c]], @p
// CHECK-NEXT:              %[[ci:.*]] = modelica.member %[[cp]], @i
// CHECK-NEXT:              %[[sum2:.*]] = modelica.add %[[sum]], %[[ci]]
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<real 0.000000e+00>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[sum2]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[zero]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }

module {
  modelica.model @Cycle {
    modelica.instance @a : !modelica.object<@C> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.instance @b : !modelica.object<@C> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.instance @c : !modelica.object<@C> {
      modelica.instance connector @p : !modelica.object<@Pin> {
        modelica.variable @v : !modelica.real
        modelica.variable flow @i : !modelica.real
      }
    }
    modelica.equations {
      modelica.connect {
        %0 = modelica.ref @a : !modelica.object<@C>
        %1 = modelica.member %0, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
        %2 = modelica.ref @b : !modelica.object<@C>
        %3 = modelica.member %2, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
        modelica.yield %1, %3 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
      modelica.connect {
        %0 = modelica.ref @b : !modelica.object<@C>
        %1 = modelica.member %0, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
        %2 = modelica.ref @c : !modelica.object<@C>
        %3 = modelica.member %2, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
        modelica.yield %1, %3 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
      modelica.connect {
        %0 = modelica.ref @c : !modelica.object<@C>
        %1 = modelica.member %0, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
        %2 = modelica.ref @a : !modelica.object<@C>
        %3 = modelica.member %2, @p : (!modelica.object<@C>) -> !modelica.object<@Pin>
        modelica.yield %1, %3 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
    }
  }
}
