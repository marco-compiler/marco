// RUN: marco-opt %s --convert-modelica-to-bmodelica | FileCheck %s

// COM: The indices of type enumeration select the position of the literal
// COM: within the enumeration, that is their ordinal minus one, whether they
// COM: are literals, values computed at runtime, induction variables or
// COM: vectors.

// COM: for c in {Color.red, Color.blue} loop x[c] = 1; end for;
// CHECK:       bmodelica.for_equation %[[c:.*]] = 1 to 3 step 2 {
// CHECK-NEXT:      bmodelica.equation {
// CHECK-NEXT:          %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:          %[[one:.*]] = bmodelica.constant 1 : index
// CHECK-NEXT:          %[[index:.*]] = bmodelica.sub %[[c]], %[[one]] : index, index -> index
// CHECK-NEXT:          %{{.*}} = bmodelica.tensor.extract %[[x]][%[[index]]]

// COM: x[Color.green] = 2;
// CHECK:       bmodelica.equation {
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[index:.*]] = bmodelica.constant 1 : index
// CHECK-NEXT:      %{{.*}} = bmodelica.tensor.extract %[[x]][%[[index]]]

// COM: y = x[p];
// CHECK:       bmodelica.equation {
// CHECK-NEXT:      %[[y:.*]] = bmodelica.variable.get @y
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[p:.*]] = bmodelica.variable.get @p
// CHECK-NEXT:      %[[ordinal:.*]] = bmodelica.cast %[[p]] : !bmodelica.int -> index
// CHECK-NEXT:      %[[one:.*]] = bmodelica.constant 1 : index
// CHECK-NEXT:      %[[index:.*]] = bmodelica.sub %[[ordinal]], %[[one]] : index, index -> index
// CHECK-NEXT:      %{{.*}} = bmodelica.tensor.extract %[[x]][%[[index]]]

// COM: z = x[Color.blue];
// CHECK:       bmodelica.equation {
// CHECK-NEXT:      %[[z:.*]] = bmodelica.variable.get @z
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[index:.*]] = bmodelica.constant 2 : index
// CHECK-NEXT:      %{{.*}} = bmodelica.tensor.extract %[[x]][%[[index]]]

// COM: w = x[{Color.green, Color.blue}];
// CHECK:       bmodelica.equation {
// CHECK-NEXT:      %[[w:.*]] = bmodelica.variable.get @w
// CHECK-NEXT:      %[[x:.*]] = bmodelica.variable.get @x
// CHECK-NEXT:      %[[from:.*]] = bmodelica.constant 1 : index
// CHECK-NEXT:      %[[to:.*]] = bmodelica.constant 2 : index
// CHECK-NEXT:      %[[step:.*]] = bmodelica.constant 1 : index
// CHECK-NEXT:      %[[range:.*]] = bmodelica.range.bounded %[[from]], %[[to]], %[[step]]
// CHECK-NEXT:      %{{.*}} = bmodelica.tensor.view %[[x]][%[[range]]]

modelica.model @M {
  modelica.variable parameter @p : !modelica.enum<@M::@Color> {
    %0 = modelica.constant #modelica<enum "green" = 2> : !modelica.enum<@M::@Color>
    modelica.bind %0 : !modelica.enum<@M::@Color>
  }
  modelica.variable @x : tensor<3x!modelica.real>
  modelica.variable @y : !modelica.real
  modelica.variable @z : !modelica.real
  modelica.variable @w : tensor<2x!modelica.real>
  modelica.equations {
    modelica.for_equation %arg0 : !modelica.enum<@M::@Color> in {
      %0 = modelica.constant #modelica<array ["red" = 1, "blue" = 3]> : tensor<2x!modelica.enum<@M::@Color>>
      modelica.yield %0 : tensor<2x!modelica.enum<@M::@Color>>
    } do {
      modelica.equation {
        %0 = modelica.ref @x : tensor<3x!modelica.real>
        %1 = modelica.subscript %0[%arg0] : (tensor<3x!modelica.real>, !modelica.enum<@M::@Color>) -> !modelica.real
        %2 = modelica.constant #modelica<int 1> : !modelica.int
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %2 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
    modelica.equation {
      %0 = modelica.ref @x : tensor<3x!modelica.real>
      %1 = modelica.constant #modelica<enum "green" = 2> : !modelica.enum<@M::@Color>
      %2 = modelica.subscript %0[%1] : (tensor<3x!modelica.real>, !modelica.enum<@M::@Color>) -> !modelica.real
      %3 = modelica.constant #modelica<int 2> : !modelica.int
      %lhs = modelica.equation_side %2 : tuple<!modelica.real>
      %rhs = modelica.equation_side %3 : tuple<!modelica.int>
      modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
    }
    modelica.equation {
      %0 = modelica.ref @y : !modelica.real
      %1 = modelica.ref @x : tensor<3x!modelica.real>
      %2 = modelica.ref @p : !modelica.enum<@M::@Color>
      %3 = modelica.subscript %1[%2] : (tensor<3x!modelica.real>, !modelica.enum<@M::@Color>) -> !modelica.real
      %lhs = modelica.equation_side %0 : tuple<!modelica.real>
      %rhs = modelica.equation_side %3 : tuple<!modelica.real>
      modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
    }
    modelica.equation {
      %0 = modelica.ref @z : !modelica.real
      %1 = modelica.ref @x : tensor<3x!modelica.real>
      %2 = modelica.constant #modelica<enum "blue" = 3> : !modelica.enum<@M::@Color>
      %3 = modelica.subscript %1[%2] : (tensor<3x!modelica.real>, !modelica.enum<@M::@Color>) -> !modelica.real
      %lhs = modelica.equation_side %0 : tuple<!modelica.real>
      %rhs = modelica.equation_side %3 : tuple<!modelica.real>
      modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
    }
    modelica.equation {
      %0 = modelica.ref @w : tensor<2x!modelica.real>
      %1 = modelica.ref @x : tensor<3x!modelica.real>
      %2 = modelica.constant #modelica<enum "green" = 2> : !modelica.enum<@M::@Color>
      %3 = modelica.constant #modelica<enum "blue" = 3> : !modelica.enum<@M::@Color>
      %4 = modelica.array %2, %3 : (!modelica.enum<@M::@Color>, !modelica.enum<@M::@Color>) -> tensor<2x!modelica.enum<@M::@Color>>
      %5 = modelica.subscript %1[%4] : (tensor<3x!modelica.real>, tensor<2x!modelica.enum<@M::@Color>>) -> tensor<2x!modelica.real>
      %lhs = modelica.equation_side %0 : tuple<tensor<2x!modelica.real>>
      %rhs = modelica.equation_side %5 : tuple<tensor<2x!modelica.real>>
      modelica.equation_sides %lhs, %rhs : tuple<tensor<2x!modelica.real>>, tuple<tensor<2x!modelica.real>>
    }
  }
}

