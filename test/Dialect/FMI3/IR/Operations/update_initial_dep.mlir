// RUN: marco-opt %s --split-input-file --update-fmi3-info | FileCheck %s

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.update_ic {
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_3" indices = {}
// CHECK-NEXT:    }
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
fmi3.var_initial_deps "der_x" indices = {} deps = [1 : i32]


// -----

// COM: Simple First Order System (2 states)

// CHECK:       fmi3.update_ic {
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_1" indices = {}
// CHECK-NEXT:    }
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_4" indices = {}
// CHECK-NEXT:    }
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
fmi3.var_initial_deps "y" indices = {} deps = [1 : i32]
fmi3.var_initial_deps "der_y" indices = {} deps = [1 : i32]


// -----

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.update_ic {
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_3" indices = {[0,1]}
// CHECK-NEXT:    }
// CHECK-NEXT:  }

bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [<@der_x, {[0,1]}>], readVariables = [<@x, {[0,1]}>] {
          bmodelica.equation_call @equation_3 {[0,1]}
        } {parallelizable = true}
      }
  }
}
fmi3.var_initial_deps "der_x" indices = {[0,1]} deps = [1 : i32]

// -----

// COM: Cycled Dep

// CHECK:       fmi3.update_ic {
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_1" indices = {}
// CHECK-NEXT:    }
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32, 2 : i32] {
// CHECK-NEXT:      bmodelica.call @kinsol_solve() : () -> ()
// CHECK-NEXT:    }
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
fmi3.var_initial_deps "der_x" indices = {[0,1]} deps = [1 : i32, 2 : i32]
fmi3.var_initial_deps "y" indices = {[0,0]} deps = [1 : i32, 2 : i32]
fmi3.var_initial_deps "y" indices = {[1,1]} deps = [1 : i32]

// -----

// COM: Simple First Order System

// CHECK:       fmi3.update_ic {
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_3" indices = {}
// CHECK-NEXT:    }
// CHECK-NEXT:    fmi3.update_condition_list [1 : i32] {
// CHECK-NEXT:      fmi3.equation_call "equation_4" indices = {[0,0]}
// CHECK-NEXT:    }
// CHECK-NEXT:  }

bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.schedule @ic {
      bmodelica.initial {
        bmodelica.schedule_block writtenVariables = [<@der_x, {[0,0]}>], readVariables = [<@x, {[0,0]}>] {
          bmodelica.equation_call @equation_3 {}
        } {parallelizable = true}
        bmodelica.schedule_block writtenVariables = [<@der_x, {[1,2]}>], readVariables = [<@x, {[1,2]}>] {
          bmodelica.equation_call @equation_4 {[0,1]}
        } {parallelizable = true}
      }
  }
}
fmi3.var_initial_deps "der_x" indices = {[0,1]} deps = [1 : i32]