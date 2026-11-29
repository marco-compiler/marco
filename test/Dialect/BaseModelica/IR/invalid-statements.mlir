// RUN: marco-opt %s --split-input-file --verify-diagnostics

bmodelica.function @breakOutsideLoop {
    bmodelica.algorithm {
        // expected-error @+1 {{must be within a for-loop or a while-loop}}
        bmodelica.break
    }
}

// -----

bmodelica.function @breakInIf {
    bmodelica.algorithm {
        %0 = bmodelica.constant #bmodelica<bool true>
        bmodelica.if (%0 : !bmodelica.bool) {
            // expected-error @+1 {{must be within a for-loop or a while-loop}}
            bmodelica.break
        }
    }
}

// -----

bmodelica.model @returnInModel {
    bmodelica.dynamic {
        bmodelica.algorithm {
            // expected-error @+1 {{must be within the algorithm of a function}}
            bmodelica.return
        }
    }
}
