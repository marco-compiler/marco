// RUN: marco-opt %s --split-input-file --modelica-instantiation | FileCheck %s
// RUN: marco-opt %s --split-input-file --modelica-instantiation=model=N | FileCheck %s

// COM: Without a Modelica model to be instantiated, nothing is instantiated and
// COM: the class definitions are erased. The other operations are kept.

// CHECK:       module {
// CHECK-NEXT:    bmodelica.model @N
// CHECK-NOT:     modelica.
// CHECK:       }

module {
    modelica.model @M {
        modelica.component @x : @Real -> !modelica.real
    }

    modelica.model @P {
        modelica.component @m : @M -> !modelica.object<@M>
    }

    bmodelica.model @N {
    }
}
