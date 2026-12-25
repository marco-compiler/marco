// RUN: marco-opt %s --runge-kutta="variant=rk4" | FileCheck %s --check-prefix=RK4 && marco-opt %s --runge-kutta="variant=heun-euler" | FileCheck %s --check-prefix=HEUN-EULER && marco-opt %s --runge-kutta="variant=bogacki-shampine" | FileCheck %s --check-prefix=BOGACKI-SHAMPINE && marco-opt %s --runge-kutta="variant=fehlberg" | FileCheck %s --check-prefix=FEHLBERG && marco-opt %s --runge-kutta="variant=cash-karp" | FileCheck %s --check-prefix=CASH-KARP && marco-opt %s --runge-kutta="variant=dormand-prince" | FileCheck %s --check-prefix=DORMAND-PRINCE

// COM: The order of the error estimate is zero for the methods that are not
// COM: adaptive, and the lower order between the two methods otherwise.

// RK4:       runtime.function @getErrorEstimateOrder() -> i64 {
// RK4-NEXT:      %[[order:.*]] = bmodelica.constant 0 : i64
// RK4-NEXT:      runtime.return %[[order]] : i64
// RK4-NEXT:  }

// HEUN-EULER:       runtime.function @getErrorEstimateOrder() -> i64 {
// HEUN-EULER-NEXT:      %[[order:.*]] = bmodelica.constant 1 : i64
// HEUN-EULER-NEXT:      runtime.return %[[order]] : i64
// HEUN-EULER-NEXT:  }

// BOGACKI-SHAMPINE:       runtime.function @getErrorEstimateOrder() -> i64 {
// BOGACKI-SHAMPINE-NEXT:      %[[order:.*]] = bmodelica.constant 2 : i64
// BOGACKI-SHAMPINE-NEXT:      runtime.return %[[order]] : i64
// BOGACKI-SHAMPINE-NEXT:  }

// FEHLBERG:       runtime.function @getErrorEstimateOrder() -> i64 {
// FEHLBERG-NEXT:      %[[order:.*]] = bmodelica.constant 4 : i64
// FEHLBERG-NEXT:      runtime.return %[[order]] : i64
// FEHLBERG-NEXT:  }

// CASH-KARP:       runtime.function @getErrorEstimateOrder() -> i64 {
// CASH-KARP-NEXT:      %[[order:.*]] = bmodelica.constant 4 : i64
// CASH-KARP-NEXT:      runtime.return %[[order]] : i64
// CASH-KARP-NEXT:  }

// DORMAND-PRINCE:       runtime.function @getErrorEstimateOrder() -> i64 {
// DORMAND-PRINCE-NEXT:      %[[order:.*]] = bmodelica.constant 4 : i64
// DORMAND-PRINCE-NEXT:      runtime.return %[[order]] : i64
// DORMAND-PRINCE-NEXT:  }

bmodelica.model @emptyModel {

}
