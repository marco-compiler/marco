// RUN: marco-opt %s --split-input-file --update-fmi3-info | FileCheck %s

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.equation_call "equation_3" indices = {}
// CHECK-NEXT:  }

bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [@der_x], readVariables = [@x] {
          bmodelica.equation_call @equation_3 {}
        } {parallelizable = true}
      }
  }
}
fmi3.initial_dependent_computation 1 {
  fmi3.variable_update "der_x" indices = {}
}

// -----

// COM: Simple First Order System (2 states)

// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.equation_call "equation_1" indices = {}
// CHECK-NEXT:    fmi3.equation_call "equation_4" indices = {}
// CHECK-NEXT:  }

bmodelica.model @Example_1 der = [<@x, @der_x>, <@y, @der_y>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [@y], readVariables = [@x] {
          bmodelica.equation_call @equation_1 {}
        } {parallelizable = true}
        bmodelica.schedule_block writtenVariables = [@der_y], readVariables = [@x] {
          bmodelica.equation_call @equation_4 {}
        } {parallelizable = true}
      }
  }
}
fmi3.initial_dependent_computation 1 {
  fmi3.variable_update "y" indices = {}
  fmi3.variable_update "der_y" indices = {}
}

// -----

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.equation_call "equation_3" indices = {}
// CHECK-NEXT:  }

bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [<@der_x, {[0,1]}>], readVariables = [<@x, {[0,1]}>] {
          bmodelica.equation_call @equation_3 {}
        } {parallelizable = true}
      }
  }
}
fmi3.initial_dependent_computation 1 {
  fmi3.variable_update "der_x" indices = {[0,0]}
  fmi3.variable_update "der_x" indices = {[1,1]}
}

// -----

// COM: Cycled Dep

// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.equation_call "equation_1" indices = {}
// CHECK-NEXT:    bmodelica.call @kinsol_solve() : () -> ()
// CHECK-NEXT:  }

bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [<@y, {[1,1]}>], readVariables = [<@x, {[0,1]}>] {
           bmodelica.equation_call @equation_1 {}
        } {parallelizable = true}
        bmodelica.schedule_block writtenVariables = [<@der_x, {[0,1]}>, <@y, {[0,0]}>], readVariables = [<@x, {[0,1]}>, <@y, {[1,1]}>] {
           bmodelica.call @kinsol_solve() : () -> ()
        } {parallelizable = true}
      }
  }
}
fmi3.initial_dependent_computation 1 {
  fmi3.variable_update "der_x" indices = {[0,0]}
  fmi3.variable_update "der_x" indices = {[1,1]}
  fmi3.variable_update "y" indices = {[0,0]}
  fmi3.variable_update "y" indices = {[1,1]}
}