// RUN: marco-opt %s --modelica-instantiation=model=M | FileCheck %s

// COM: Redeclarations of packages, functions and components.
// COM: The constants of the redeclared package are used for the dimensions, and
// COM: the function redeclared by the class-extends redeclaration is
// COM: instantiated once.
// COM:
// COM: partial package PartialMedium
// COM:   constant Integer nX;
// COM:   replaceable partial function h
// COM:     input Real T;
// COM:     output Real y;
// COM:   end h;
// COM: end PartialMedium;
// COM: package Water
// COM:   extends PartialMedium(nX = 2);
// COM:   redeclare function extends h
// COM:   algorithm
// COM:     y := 4184 * T;
// COM:   end h;
// COM: end Water;
// COM: model Volume
// COM:   replaceable package Medium = PartialMedium;
// COM:   Real X[Medium.nX];
// COM:   Real e = Medium.h(X[1]);
// COM: end Volume;
// COM: model M
// COM:   Volume v1(redeclare package Medium = Water);
// COM:   Volume v2(redeclare package Medium = Water);
// COM:   replaceable Real r = 1;
// COM:   M2 m2(redeclare Integer n = 3);
// COM:   model M2
// COM:     replaceable Real n = 1;
// COM:   end M2;
// COM: end M;

// CHECK:       modelica.model @M {
// CHECK:           modelica.instance @v1 : !modelica.object<@Volume> {
// CHECK-NEXT:          modelica.variable @X : tensor<2x!modelica.real>
// CHECK:               modelica.call @Water.h
// CHECK:           modelica.instance @v2 : !modelica.object<@Volume> {
// CHECK-NEXT:          modelica.variable @X : tensor<2x!modelica.real>
// CHECK:               modelica.call @Water.h
// CHECK:           modelica.instance @m2 : !modelica.object<@M::@M2> {
// CHECK-NEXT:          modelica.variable @n : !modelica.int {
// CHECK-NEXT:              %[[n:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:              modelica.bind %[[n]]

// CHECK:       modelica.function @Water.h {
// CHECK-NEXT:      modelica.variable input @T : !modelica.real
// CHECK-NEXT:      modelica.variable output @y : !modelica.real
// CHECK-NEXT:      modelica.algorithm {
// CHECK-NOT:   modelica.function

module {
  modelica.package partial @PartialMedium {
    modelica.component constant @nX : @Integer -> !modelica.int
    modelica.function replaceable partial @h {
      modelica.component input @T : @Real -> !modelica.real
      modelica.component output @y : @Real -> !modelica.real
    }
  }
  modelica.package @Water {
    modelica.extends @PartialMedium {
      modelica.modify @nX {
        %0 = modelica.constant #modelica<int 2> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
    }
    modelica.function redeclare extends @h {
      modelica.extends inherited
      modelica.algorithm {
        modelica.assignment {
          %0 = modelica.ref @y : !modelica.real
          %1 = modelica.constant #modelica<int 4184> : !modelica.int
          %2 = modelica.ref @T : !modelica.real
          %3 = modelica.mul %1, %2 : (!modelica.int, !modelica.real) -> !modelica.real
          modelica.assignment_sides %0 = %3 : !modelica.real = !modelica.real
        }
      }
    }
  }
  modelica.model @Volume {
    modelica.package replaceable short @Medium {
      modelica.extends @PartialMedium
    }
    modelica.component @X : @Real -> tensor<?x!modelica.real> dims [?] {
      %0 = modelica.ref @Medium::@nX : !modelica.int
      modelica.yield %0 : !modelica.int
    }
    modelica.component @e : @Real -> !modelica.real {
      %0 = modelica.ref @X : tensor<?x!modelica.real>
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.subscript %0[%1] : (tensor<?x!modelica.real>, !modelica.int) -> !modelica.real
      %3 = modelica.call @Medium::@h(%2) : (!modelica.real) -> !modelica.real
      modelica.bind %3 : !modelica.real
    }
  }
  modelica.model @M {
    modelica.component @v1 : @Volume -> !modelica.object<@Volume> {
      modelica.package redeclare short @Medium {
        modelica.extends @Water
      }
    }
    modelica.component @v2 : @Volume -> !modelica.object<@Volume> {
      modelica.package redeclare short @Medium {
        modelica.extends @Water
      }
    }
    modelica.component replaceable @r : @Real -> !modelica.real {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      modelica.bind %0 : !modelica.int
    }
    modelica.component @m2 : @M2 -> !modelica.object<@M::@M2> {
      modelica.component redeclare @n : @Integer -> !modelica.int {
        %0 = modelica.constant #modelica<int 3> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
    }
    modelica.model @M2 {
      modelica.component replaceable @n : @Real -> !modelica.real {
        %0 = modelica.constant #modelica<int 1> : !modelica.int
        modelica.bind %0 : !modelica.int
      }
    }
  }
}
