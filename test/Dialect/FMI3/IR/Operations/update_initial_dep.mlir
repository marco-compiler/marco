// RUN: marco-opt %s --split-input-file --update-fmi3-info | FileCheck %s

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.equation_call "equation_3"
// CHECK-NEXT:  }

bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [@der_x], readVariables = [] {
          bmodelica.equation_call @equation_3 {}
        } {parallelizable = true}
      }
  }
}
fmi3.initial_dependent_computation 1 {
  fmi3.equation_call "der_x"
}

// -----

// COM: Simple First Order System (2 states)

// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.equation_call "equation_1"
// CHECK-NEXT:    fmi3.equation_call "equation_4"
// CHECK-NEXT:  }

bmodelica.model @Example_1 der = [<@x, @der_x>, <@y, @der_y>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [@y], readVariables = [] {
          bmodelica.equation_call @equation_1 {}
        } {parallelizable = true}
        bmodelica.schedule_block writtenVariables = [@der_y], readVariables = [] {
          bmodelica.equation_call @equation_4 {}
        } {parallelizable = true}
      }
  }
}
fmi3.initial_dependent_computation 1 {
  fmi3.equation_call "y"
  fmi3.equation_call "der_y"
}