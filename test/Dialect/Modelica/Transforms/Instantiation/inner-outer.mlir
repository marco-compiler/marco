// RUN: marco-opt %s --split-input-file --modelica-instantiation=model=M --verify-diagnostics | FileCheck %s

// COM: Outer components refer to the inner components of the enclosing
// COM: instances.

// CHECK-LABEL: modelica.model @M {
// CHECK:           modelica.instance @world : !modelica.object<@World> {
// CHECK-NEXT:          modelica.variable parameter @g : !modelica.real {
// CHECK-NEXT:              modelica.constant #modelica<int 10>
// CHECK:           modelica.instance @b : !modelica.object<@Body> {
// CHECK-NEXT:          modelica.variable @f : !modelica.real {
// CHECK-NEXT:              %[[world:.*]] = modelica.ref @world : !modelica.object<@World>
// CHECK-NEXT:              %[[g:.*]] = modelica.member %[[world]], @g
// CHECK-NEXT:              modelica.bind %[[g]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }

modelica.model @World {
    modelica.component parameter @g : @Real -> !modelica.real {
        %0 = modelica.constant #modelica<real 9.81> : !modelica.real
        modelica.bind %0 : !modelica.real
    }
}

modelica.model @Body {
    modelica.component outer @world : @World -> !modelica.object<@World>
    modelica.component @f : @Real -> !modelica.real {
        %0 = modelica.ref @world : !modelica.object<@World>
        %1 = modelica.member %0, @g : (!modelica.object<@World>) -> !modelica.real
        modelica.bind %1 : !modelica.real
    }
}

modelica.model @M {
    modelica.component inner @world : @World -> !modelica.object<@World> {
        modelica.modify @g {
            %0 = modelica.constant #modelica<int 10> : !modelica.int
            modelica.bind %0 : !modelica.int
        }
    }
    modelica.component @b : @Body -> !modelica.object<@Body>
}

// -----

// COM: Missing inner components are added at the top level.

// CHECK-LABEL: modelica.model @M {
// CHECK:           modelica.instance @world : !modelica.object<@World> {
// CHECK-NEXT:          modelica.variable parameter @g : !modelica.real {
// CHECK-NEXT:              modelica.constant #modelica<real 9.810000e+00>
// CHECK:           modelica.instance @b : !modelica.object<@Body> {
// CHECK:               modelica.ref @world

modelica.model @World {
    modelica.component parameter @g : @Real -> !modelica.real {
        %0 = modelica.constant #modelica<real 9.81> : !modelica.real
        modelica.bind %0 : !modelica.real
    }
}

modelica.model @Body {
    // expected-warning @+1 {{no inner declaration for the outer component 'b.world', adding one at the top level}}
    modelica.component outer @world : @World -> !modelica.object<@World>
    modelica.component @f : @Real -> !modelica.real {
        %0 = modelica.ref @world : !modelica.object<@World>
        %1 = modelica.member %0, @g : (!modelica.object<@World>) -> !modelica.real
        modelica.bind %1 : !modelica.real
    }
}

modelica.model @M {
    modelica.component @b : @Body -> !modelica.object<@Body>
}
