// RUN: marco-opt %s --pantelides --verify-diagnostics | FileCheck %s

// COM: f = sin(time)
// COM: d = der(f)
// COM:
// COM: The first equation is differentiated, and the differentiated equation
// COM: is added also to the initial conditions model.

// CHECK-LABEL: bmodelica.model @Test

// expected-warning @+1 {{the index of the model has been reduced, but the dummy derivatives method is not supported yet: the model may result overdetermined}}
bmodelica.model @Test der = [<@f, @der_f>] {
    bmodelica.variable @f : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @d : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @der_f : !bmodelica.variable<!bmodelica.real>

    %t0 = bmodelica.equation_template inductions = [] attributes {id = "t0"} {
        %0 = bmodelica.variable.get @f : !bmodelica.real
        %1 = bmodelica.time : !bmodelica.real
        %2 = bmodelica.sin %1 : !bmodelica.real -> !bmodelica.real
        %3 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %4 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
        bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    %t1 = bmodelica.equation_template inductions = [] attributes {id = "t1"} {
        %0 = bmodelica.variable.get @d : !bmodelica.real
        %1 = bmodelica.variable.get @der_f : !bmodelica.real
        %2 = bmodelica.equation_side %0 : tuple<!bmodelica.real>
        %3 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
        bmodelica.equation_sides %2, %3 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }

    bmodelica.initial {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1
    }

    bmodelica.dynamic {
        bmodelica.equation_instance %t0
        bmodelica.equation_instance %t1
    }

    // CHECK:       %[[derived:.*]] = bmodelica.equation_template inductions = [] {
    // CHECK-NEXT:      bmodelica.constant
    // CHECK-NEXT:      bmodelica.variable.get @der_f
    // CHECK:           bmodelica.cos

    // CHECK:       bmodelica.initial {
    // CHECK-COUNT-2:   bmodelica.equation_instance %{{.*}}
    // CHECK-NEXT:      bmodelica.equation_instance %[[derived]]
    // CHECK-NEXT:  }

    // CHECK:       bmodelica.dynamic {
    // CHECK-DAG:       bmodelica.equation_instance %[[derived]]
}
