// RUN: marco-opt %s --modelica-instantiation=model=M | FileCheck %s

// COM: Conditional components are removed together with their connections,
// COM: as well as the components and connections
// COM: deselected by selective model extension.
// COM:
// COM: connector Pin
// COM:   Real v;
// COM:   flow Real i;
// COM: end Pin;
// COM: model Component
// COM:   parameter Boolean useAux = false;
// COM:   Pin p;
// COM:   Pin aux if useAux;
// COM: equation
// COM:   connect(p, aux);
// COM: end Component;
// COM: model Base
// COM:   Pin a, b;
// COM:   Component friction;
// COM: equation
// COM:   connect(a, b);
// COM:   connect(a, friction.p);
// COM: end Base;
// COM: model M
// COM:   Component c1;
// COM:   Component c2(useAux = true);
// COM:   extends Base(break friction, break connect(a, b));
// COM: end M;

// CHECK:       modelica.model @M {
// CHECK:           modelica.instance @c1 : !modelica.object<@Component> {
// CHECK-NOT:           @aux
// CHECK:           modelica.instance @c2 : !modelica.object<@Component> {
// CHECK:               modelica.instance connector @aux : !modelica.object<@Pin>
// CHECK:           modelica.instance connector @a
// CHECK:           modelica.instance connector @b
// CHECK-NOT:       @friction
// CHECK:           modelica.equations {
// CHECK-NEXT:          modelica.connect {
// CHECK-NEXT:              %[[c2:.*]] = modelica.ref @c2
// CHECK-NEXT:              %[[p:.*]] = modelica.member %[[c2]], @p
// CHECK-NEXT:              %[[c2:.*]] = modelica.ref @c2
// CHECK-NEXT:              %[[aux:.*]] = modelica.member %[[c2]], @aux
// CHECK-NEXT:              modelica.yield %[[p]], %[[aux]]
// CHECK-NEXT:          } {lhsOutside, rhsOutside}
// CHECK-NEXT:      }

module {
  modelica.connector @Pin {
    modelica.component @v : @Real -> !modelica.real
    modelica.component flow @i : @Real -> !modelica.real
  }
  modelica.model @Component {
    modelica.component parameter @useAux : @Boolean -> !modelica.bool {
      %0 = modelica.constant #modelica<bool false> : !modelica.bool
      modelica.bind %0 : !modelica.bool
    }
    modelica.component @p : @Pin -> !modelica.object<@Pin>
    modelica.component @aux : @Pin -> !modelica.object<@Pin> if {
      %0 = modelica.ref @useAux : !modelica.bool
      modelica.yield %0 : !modelica.bool
    }
    modelica.equations {
      modelica.connect {
        %0 = modelica.ref @p : !modelica.object<@Pin>
        %1 = modelica.ref @aux : !modelica.object<@Pin>
        modelica.yield %0, %1 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
    }
  }
  modelica.model @Base {
    modelica.component @a : @Pin -> !modelica.object<@Pin>
    modelica.component @b : @Pin -> !modelica.object<@Pin>
    modelica.component @friction : @Component -> !modelica.object<@Component>
    modelica.equations {
      modelica.connect {
        %0 = modelica.ref @a : !modelica.object<@Pin>
        %1 = modelica.ref @b : !modelica.object<@Pin>
        modelica.yield %0, %1 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
      modelica.connect {
        %0 = modelica.ref @a : !modelica.object<@Pin>
        %1 = modelica.ref @friction : !modelica.object<@Component>
        %2 = modelica.member %1, @p : (!modelica.object<@Component>) -> !modelica.object<@Pin>
        modelica.yield %0, %2 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
    }
  }
  modelica.model @M {
    modelica.component @c1 : @Component -> !modelica.object<@Component>
    modelica.component @c2 : @Component -> !modelica.object<@Component> {
      modelica.modify @useAux {
        %0 = modelica.constant #modelica<bool true> : !modelica.bool
        modelica.bind %0 : !modelica.bool
      }
    }
    modelica.extends @Base {
      modelica.deselect @friction
      modelica.deselect_connect {
        %0 = modelica.ref @a : !modelica.object<@Pin>
        %1 = modelica.ref @b : !modelica.object<@Pin>
        modelica.yield %0, %1 : !modelica.object<@Pin>, !modelica.object<@Pin>
      }
    }
  }
}
