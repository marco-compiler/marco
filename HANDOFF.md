# Native Modelica frontend: status and handoff

Work in progress on a native frontend that flattens Modelica models. Nothing
below was committed as of 2026-11-29: see the working tree at the end.

## Pipeline

```
.mo --(Parser/Modelica)--> AST --(Lowering/Modelica)--> modelica dialect (class tree)
    --modelica-instantiation--> instance tree
    --modelica-connection-expansion--> connection equations
    --modelica-flattening--> flat model
    --modelica-equation-expansion--> for/if-equations known at compile time expanded
    --modelica-conversion-preparation--> equation asserts, uncalled functions
                                         and other classes removed
    --modelica-if-equation-to-expression--> if-equations merged into equations
    --convert-modelica-to-bmodelica--> bmodelica (existing backend)
```

The passes between flattening and conversion take the non-local rewrites out
of the conversion, which is being moved to the dialect conversion driver: the
conversion expects their output (it reports unexpanded for-equations and
remaining if-equations), and its tests start from it. The evaluation of
parameters and constants at compile time is shared through
`ParameterEvaluator` (`Dialect/Modelica/Transforms`). Records are still
flattened by the conversion: the plan is to convert them locally once the
conversion uses patterns, rather than with a pre-pass.

`marco` chooses the parser for each input file: `.mo` files go to the native
frontend, `.bmo` files to the Base Modelica parser, and Modelica is the default
(standard input included). All these files are processed by a single `-mc1`
job, as Modelica files aren't compiled individually and then linked. Marco
doesn't run any other compiler: Base Modelica code produced by other tools is
passed as `.bmo` files.

- At most one `.bmo` file is accepted. It can be mixed with `.mo` files, for
  example providing functions.
- Once the module is in Base Modelica it must contain at most one model
  (`SingleModelVerifierPass`). The Modelica passes always run when there are
  `.mo` files, and do nothing on what doesn't concern them: if `--model` is
  empty or names no Modelica class, the instantiation instantiates nothing
  and erases the classes. Whether `--model` names an existing model is
  checked by `SingleModelVerifierPass`, once the module is in Base Modelica.
- Invalid Base Modelica is reported with errors: in the lowerers, assertions
  are only for invariants. Use `lowerSingleValue`, `getLiteralRange`,
  `checkSubscripts` and `checkOperands` of `Lowerer` (ops inferring their
  types abort if created on invalid operands). Base Modelica has no
  `redeclare` or `replaceable`, which are just reserved words.
- Ops reading memory or variables must declare it: `bmodelica.variable.get`
  has a read effect, for CSE, and `AggressiveLICMPass` relies on the effects
  to hoist only reads of memory that the loop doesn't write, and allocations
  that it doesn't free.
- `FunctionDefaultValuesConversionPass` runs before `ExplicitCastInsertionPass`,
  so the default values passed to the calls get cast like the other
  arguments, arrays included, and the casts see calls with all the arguments.
- The declaration equations of the variables of functions become
  `bmodelica.default` ops, for inputs, outputs and protected variables alike,
  and are computed in the order of their dependencies
  (`FunctionDefaultValuesConversionPass`, `PureFunctionInliningPass`).
  Default values depending on each other are an error of the
  `bmodelica.function` verifier, so the passes can assume they are acyclic.
- `--model` is ignored, by design, when all the inputs are Base Modelica: the
  single-model check leaves nothing to choose.
- LLVM IR files are compiled by clang and linked by the driver, so `-mc1`
  doesn't need to link them and accepts only one.

- `-emit-mlir-modelica` emits the class tree right after the lowering of the
  classes (no `--model` needed).
- `-emit-mlir-bmodelica` emits the flat model in the Base Modelica dialect.
- `ASTAction` parses the files, with one method per language.
  `CodeGenAction::generateMLIR` lowers them to the starting module.
  `buildMLIRBaseModelicaGenerationPipeline` adds the flattening
  (`buildMLIRFlatteningPipeline`: instantiation, connection expansion and
  flattening), the passes preparing the conversion, the conversion to Base
  Modelica and the single-model check, all in the same pass manager as the
  rest of the compilation.

## Where things are

| Component | Headers | Sources | Tests |
|---|---|---|---|
| AST | `include/marco/AST/Modelica/` | `lib/AST/Modelica/` | |
| Parser | `include/marco/Parser/Modelica/` | `lib/Parser/Modelica/` | `unittest/Parser/Modelica/` |
| Lowering | `include/marco/Codegen/Lowering/Modelica/` | `lib/Codegen/Lowering/Modelica/` | `unittest/Codegen/Lowering/Modelica/` |
| Dialect | `include/marco/Dialect/Modelica/IR/` | `lib/Dialect/Modelica/IR/` | `test/Dialect/Modelica/IR/` |
| Passes | `include/marco/Dialect/Modelica/Transforms/` | `lib/Dialect/Modelica/Transforms/` | `test/Dialect/Modelica/Transforms/` |
| Conversion | `include/marco/Codegen/Conversion/ModelicaToBaseModelica/` | `lib/Codegen/Conversion/ModelicaToBaseModelica/` | `test/Codegen/Conversion/ModelicaToBaseModelica/` |

Driver and frontend wiring: `lib/Frontend/` (`CompilerInvocation.cpp`,
`FrontendActions.cpp`), `tool/marco-opt/marco-opt.cpp`. End-to-end tests:
`test/Driver/`, `test/Frontend/Actions/`, `test/Simulation/ida/native-frontend.mo`.

## LLVM fork changes (also uncommitted)

The driver flags live in the LLVM fork (`llvm-project`, branch `marco-llvm`),
not in this repository. Modified files:
`clang/include/clang/Driver/Options.td` (`-emit-mlir-bmodelica`; the options
running an external Modelica compiler, `-emit-base-modelica` and marco's
`-emit-mlir` removed, the latter back to the original alias of `-emit-fir`),
`clang/include/clang/Driver/Types.def` (`mlir-bmodelica`, `.bmo.mlir`),
`clang/lib/Driver/Types.cpp`, `clang/lib/Driver/Driver.cpp`,
`clang/lib/Driver/ToolChains/Marco.cpp`, `clang/lib/Driver/ToolChain.cpp`,
`clang/include/clang/Basic/DiagnosticDriverKinds.td`.

In `Driver.cpp`, `BuildMarcoActions` also passes the `.bmo` files to the
Modelica job, and runs before the other inputs are queued, so that the model
precedes the static libraries on the link line.

Commit these changes in the fork as well, then rebuild and reinstall LLVM on
each PC, and MARCO after it. On 2026-11-22 this was done for
`install/llvm/rel-with-assertions`. An install in
`install/llvm-project/rel-with-deb-info` (other PC) predates the change to
`BuildMarcoActions`: `test/Driver/mixed-languages.mo` fails with it.

## Runtime changes (also uncommitted)

`marco-runtime`, branch `mscuttari/sundials`,
`lib/Solvers/KINSOL/Instance.cpp`: `solve()` accepts `KIN_INITIAL_GUESS_OK`,
and restarts from the last iterate on `KIN_MXNEWT_5X_EXCEEDED`. Commit it
there, and rebuild the runtime on the other PCs:
`test/Simulation/ida/parallel-resistors.mo` needs it.

Don't replace the restarts with `KINSetMaxNewtonStep(1e10)`: it broke 24 of
505 working nonlinear solves, while the restarts broke none. SUNDIALS prints
"Five consecutive steps..." on stderr at each restart, also when the solve
then succeeds.

## Design decisions on the modelica dialect

- **Indexing is zero-based**: subscripts and the dimension operands of `size`
  and `cat`. The lowerer converts from the one-based source: literals and range
  bounds are shifted, anything else gets `- 1`, `end` lowers to the size.
  Boolean and enumeration indices select the position of the value
  (`false` before `true`, literals in declaration order); `enum_to_integer`
  keeps the one-based ordinal, as it's a value.
- **Type inference**: every op computing a value lists
  `InferTypeOpAdaptorWithIsCompatible`. Its `inferReturnTypes` contains the
  inference, or calls the function shared with the ops of the same kind
  (`inferNumericToReal`, `inferRelational`, …) in `OpUtils.h`, which also has
  the inference helpers; there is no common base op for it. The type
  predicates (`isScalarType`, `isCoercibleTo`, …) are in `Types.h`.
- **One `modelica.ref`** with a `SymbolRefAttr` name: a simple name (`@x`) is
  looked up from the enclosing scope, a composite one
  (`@Modelica::@Constants::@pi`, global if rooted at `@"."`) starts with a
  class. Use `hasSimpleName()` / `getSimpleName()`; connect-equations,
  assignments and the passes after instantiation require simple names.
- **One op per class restriction**: `modelica.class`, `model`, `block`,
  `record`, `connector`, `type`, `package`, `function`, `operator`, sharing
  `ClassInterface` and the `Modelica_ClassBaseOp` TableGen base. `operator
  record`, `expandable connector` and `operator function` are unit attributes.
  The same `modelica.model` / `modelica.function` ops are the result of the
  instantiation (top-level, containing variables and instances); the
  instantiated root is always a `modelica.model`, whatever its restriction.
  `modelica.instance` marks connector instances with `connector` /
  `expandable connector`. There is no class-kind enum.
- **One op per language construct**: `zeros`, `ones`, `fill` stay separate;
  so do `for_equation`/`for`, `if_equation`/`if`, `when_equation`/`when`.
  The if-expression is `modelica.if_expr`.
- **Connection expansion on index sets**: `modelica-connection-expansion`
  builds a graph whose vertices are `(variable, side)` pairs (inside or
  outside of the connector), each with the index set of the variable (scalars
  are rank 1 `{0}`). The edges are the connect-equations, as an equation
  index set (the for-equation ranges) plus an access function per side.
  Connection sets are a piecewise representative map over the vertices.
  Equations are emitted as for-equations over index sets, with no
  per-element work for offset, constant and permutation accesses, except for
  the sums of the flow variables and the self-relations below. The flow
  families keep their reductions compact (`FlowReduction`), but `emitEquations`
  expands them into a balanced sum with one term per element, until the
  matching can solve an equation for an element within a sum (see the open
  items). Per-point fallbacks, all marked with TODOs:
  - strided accesses (`a[2 * k]`) and self translations by more than one
    element (`x[k] ~ x[k + 2]`), which need ranges with a step;
  - self permutations (`x[i, j] ~ x[j, i]`) and self translations along more
    than one dimension (`x[i, j] ~ x[i + 1, j + 1]`), whose sets are not
    boxes;
  - the comparison of the inside and outside sides of the same variable,
    when their maps to the representatives use different dimensions;
  - for-equation ranges that are not a `modelica.range` or have a step other
    than 1;
  - for-equation ranges and slices whose bounds depend on the iterators of
    the enclosing for-equations (the iterators are enumerated).

  The per-point work grows linearly with the number of elements (the unit
  tests count it), but the index sets made of many ranges are slow to build
  (see the open items). Unit tests are in `unittest/Dialect/Modelica/`.
- **Bmodelica conversion** rebuilds integer index arithmetic directly on
  `index` values, to keep the accesses affine. The access analysis looks
  through casts among integer types, as for the iterators of the reductions.
  Unused ops are erased at the end, not during the conversion.
- **`AccessFunctionGeneric::map` gives no indices for empty indices**, so it
  must not get a special case for scalar equations. Their accesses to array
  elements are `AccessFunctionConstant` (without inductions any subscript is
  constant), which gives the accessed elements. Losing them drops dependencies
  and gives wrong results that vary from one compilation to the other.
- **The functions created from model algorithms receive the time as an
  argument**. Never read `bmodelica.time` within them: the dependency analysis,
  IDA and the Runge-Kutta solvers only see the uses of the time in equations.
- **`bmodelica.break` and `bmodelica.return` terminate their block**: both
  frontends drop the statements following them, which are unreachable.
- **MCIM groups hold only the equations whose accessed indices are all in the
  variable space**. The others, as with a whole-array access in a graph whose
  variables are restricted to their unmatched indices, are stored as points
  (`getGroupKeys` in `MCIM.cpp`).
- **Runge-Kutta stages evaluate the model at the stage**: each stage computes
  the stage values of all the states, then copies of the equations the
  derivatives depend on, at time `t + c_i * h` and writing per-stage variables
  (`rk_s<i>_` states, `rk_k<i>_` slopes, `rk_a<i>_` other variables). The
  derivatives at the new point are computed after the step, together with the
  other variables. The error of the adaptive methods is an absolute value.
- **An equation matched with an element within a reduction is rewritten** by
  the matching pass, which otherwise leaves the matching unchanged: `sum(x)`
  becomes `x[k] + sum(x[remaining])`, the remaining elements being slices of
  the variable (`splitMatchedElementFromReduction`). The reductions implement
  `ReductionOpInterface` (`sum` and `product`), which creates the
  reduction of the slices and combines the results. Only reductions of a
  variable or of its views, in equations with a single matched element.
- **Records are values**. Instantiation creates a top-level `modelica.record`
  for each record class used as a type, containing the variables of its
  elements (records being variables of object type), and its constructor
  function (`<record>.constructor`, inlined), referred to by the record. The
  objects of records refer to the instantiated records, and the components of
  functions can be records. The declaration equation of a record gives the
  values of its elements, as members of the value, unless the element has a
  value written outside of the record (`R r(x = 1) = R(2)`).
- **Flattening expands the records**: equations and assignments between
  records become the ones between their elements, and the instances of
  records used as values, such as function arguments, become calls to the
  constructors with the flattened variables. The members of other record
  values are kept.
- **The conversion flattens nested records** into Base Modelica records whose
  components are the primitive elements, named after their dotted paths, so
  that the backend never sees nested records. Record values that are not
  used as a whole are kept as the enclosing record and the path. The
  constructors are converted into `record_create`.
- **Subtyping of records**: the value of a binding or of an assignment must
  have the elements of the destination, and the sides of an equation the same
  elements. Instantiation and flattening report it, and so do the verifiers of
  `bind`, `assignment_sides` and `equation_sides`, which compare only
  instantiated records (the ones with a constructor).
- **Subscripts after a member** apply to the dimensions of the value they are
  applied to: `a.x[2]` with `a` an array becomes `a.x[:, 2]` in the IR.
- **Record constructors**: the protected elements, the constants and the
  final elements with a declaration equation are not inputs, and are computed
  from their declaration equations. The records of functions with modified
  elements (`R r(x = 1)`) are built by the constructor with named arguments.
- **Flattening takes the members** of the records built by if-expressions,
  array constructors, `fill` and subscripts of them from the records they are
  built from (`pushMembers`), so that no array of records nor selection of
  records reaches the conversion. The arrays of instances of records used as
  values are built element by element by an array constructor.
- **Overloaded operators** of operator records are resolved by the lowering,
  which knows the classes: the operator is a call to the function of the
  operator (an operator function, or one of the functions of an operator)
  whose inputs match the operands, the operands that are not records being
  converted by the `'constructor'` functions when needed. Calls to operator
  records use their `'constructor'` functions, if any. Arrays of operator
  records are operated element by element by an array constructor, except
  `*`, `/` and `^` between two arrays.
- The **conversion keeps the nested records** as the enclosing record, the
  path and the indices of the arrays of records along the path, until they
  are used as values; their sizes are the ones of their first element, and
  the arrays of them used as values are created element by element.
- **Bmodelica ranges include both bounds**. Use `getRangeIndices` to get the
  values of a constant range.

## Conventions

- All ops are in `Ops.td`, grouped by `//===---===//` section comments.
- TableGen layout: multi-line `(ins`/`(outs`/`(region`/`!con(` lists have
  one item per line and the closing `);` on its own line. Descriptions are
  wrapped at 80 columns, never splitting an inline code span.
- Examples in descriptions only when they aren't trivial.
- Headers only under `include/`; include guards follow the path, with no `LIB`.
- Never cite section, chapter or version numbers of the language specification
  in code, TableGen or tests.
- The existing code isn't clang-format clean: format only the changed lines
  (`clang-format --lines=...`).
- Don't commit `MLS.pdf`.
- Lit needs a Python with the `lit` module (here `/usr/bin/python3 bin/llvm-lit`
  from `build/`).

## Status

2026-11-29: lit 794 passed and 1 expected failure out of 795, unit tests
454/454. The last changes (`isComponentReference` and the parsing of the
equation sides moved into anonymous namespaces) were only built: rerun lit
and the unit tests first. 2026-11-26, with LLVM and the runtime rebuilt with the changes
above: lit 785 passed and 1 expected failure out of 786, unit tests 454/454,
simulation tests also passing when all compiled at `-O2` or `-O3` (116 each),
clang driver tests without failures.

## Open items

- **Array indices given by parameters crash the backend**: `y = x[p]` with an
  Integer or enumeration parameter `p` aborts with "Can't compute the
  accesses" (`EquationBridge.cpp`), as the access isn't affine.

- **Functions can't be called across languages** when `.mo` and `.bmo` files
  are mixed ("unknown function", "was not declared"). Postponed: a possible
  approach is declaring the functions of both languages before lowering any
  body.
- `.mlir` files can't be combined with Modelica ones: the driver compiles each
  in a job of its own, which fails with "no model found" if it has no model.
- Lit compiles only some simulation tests at `-O2` and `-O3`: after changing
  an optimization, compile all of them at those levels too.
- Valid models rejected, found while testing the Runge-Kutta solvers, with
  any solver: array attributes such as `fixed = {true, false}` ("must be known
  at compile time"), and arrays whose elements are only partly states
  (`der(x[1]) = x[2]; x[2] = time - x[1]` is "underdetermined").
- The adaptive Runge-Kutta step control in the runtime doubles the step only
  after exactly one rejection, not after a first-try success.
- Modelica frontend, for-statements: a zero step is not rejected and doesn't
  terminate, steps must be known at compile time, and multiple iterators
  overflow the stack with millions of iterations of the outer loop (the
  induction variables are allocated within the loop). The last problem also
  affects nested for-statements in Base Modelica.
- **Other Base Modelica inputs silently compiled wrong**: `y.foo` with a scalar
  `y` is compiled as `y`, and equations that are just expressions (`x;`) or
  calls are dropped with at most a warning.
- Valid Base Modelica rejected: `abs` of an array (the shape is doubled), an
  annotation right after the variables, `end when` closing a when-equation
  (the parser wants `end if`).
- Invalid Base Modelica failing after the lowering: record constructors with
  the wrong number of arguments (assertion), recursive records (out of
  memory).
- `emitUndeclaredFunctionError` prints "Available symbol: ..." on stdout, a
  leftover of debugging.
- `lib/AST/BaseModelica/Node/ASTNode.cpp` isn't built and looks like a stale
  copy of `lib/AST/BaseModelica/ASTNode.cpp`.
- **Equations matched with an element within other operations than `sum` and
  `product`** can't be solved: `max(x)` and `min(x)` (they could implement
  `ReductionOpInterface`, but the result can't be solved for the
  element), function calls, reductions with iterators
  (`sum(x[i] for i in ...)`), and for-equations matched with more than one
  element. The matching pass reports them ("uses 'x' only as a whole"). The
  connection expansion works around it by expanding the flow
  reductions: once the matching is fixed, restore their emission (TODO in
  `emitEquations`).
- Not tested end to end: reductions and subscripts over Real ranges, whose
  upper bound is now included by the access analysis.
- Suspected, not verified: `areExpressionOperandsEquivalent` considers any two
  iterators of reductions as equal, so `CallCSE` could merge different calls.
- **The compilation is nondeterministic**: compiling the same model twice can
  order the equations and variables of a KINSOL system differently, which can
  decide whether a nonlinear solve converges. Compare solver changes on the
  same executable, over several compilations.
- **IDA can drift off algebraic equations** without reporting it: with
  `y = sinh(x); 0.01 * x + y = 1000 * (time + 1)` some compilations are exact
  at time 0 and have a residual of 18 at time 1, also with tight tolerances
  (same with `y = x^5` and 50 instead of 1000, residual 0.08).
- KINSOL still fails on some loops, e.g. the parallel resistors at 1e9 A.
- Compiling large junctions is slow in the backend, with or without the
  expansion: about 50 s for 300 connected elements, over a minute for 1000.

- The simulation tests exist both as `.bmo` (Base Modelica parser) and `.mo`
  (native frontend), with the same expected output. The `.mo` copy of
  `der-function-call` is XFAIL, as the native frontend doesn't support
  derivative definitions of functions yet.
- Records not supported yet: if-expressions selecting arrays of records
  within functions, `*`, `/` and `^` between two arrays of
  operator records, the `'0'` and `'String'` operators. When-equations are
  not supported at all, records or not.
- The Base Modelica path still crashes on nested records in the backend
  (`RecordCreateOpUnpackPattern`, `unpackBindingEquationOp`); the native
  frontend avoids them by flattening the nested records.
- An array times a scalar, with the array on the left (`{1, 2, 3} * time`),
  fails with "'bmodelica.mul' op failed to infer returned types":
  `MulOp::inferReturnTypes` has no case for it, while the scalar on the left
  works. The lowering of that operand order must be checked too.
- Pantelides hits `llvm_unreachable` (`createFunctionPartialDerivative`)
  instead of reporting an overdetermined model, when it tries to
  differentiate a call to a function without derivative.

- Decide whether to keep `Connections.root`, `Connections.potentialRoot` and
  `Connections.uniqueRoot` as separate ops.
- Rerun the sweep over the Modelica Standard Library examples (flatten and
  convert counts). The earlier harness is gone, and the `marco` driver stops on
  unsupported library classes (e.g. `Clocked`), so a harness that flattens one
  model at a time is needed.
- Known gaps: clocked operators.
- Ranges with a step in `marco::modeling`, to keep the strided cases of the
  connection expansion compact (now per-point fallbacks).
- Index sets made of many ranges in `marco::modeling`: `IndexSet::insert`
  scans all the ranges, `getCompactRanges` is quadratic in their number, and
  in Debug builds each update checks the whole tree. Building them in bulk
  (`IndexSet(ArrayRef<MultidimensionalRange>)`, also used by `intersect`)
  breaks the fan-out invariant of the R-tree for some numbers of ranges (e.g.
  200), failing a Debug assertion. The connection expansion avoids most of
  these operations on its per-point paths.
- Non-affine indices in connect-equations: they need the evaluation of
  Modelica expressions.
- The `marco::modeling` Debug assertions make million-element index sets slow:
  the scaling lit test uses 10^5 elements, and the `selfChain` unit test takes
  about 30 s in Debug.

## Next steps

Proposed during the review, none started:

- Move `getPromotedNumericType` and `mergeShapes` from `Types.h` to the
  `detail` namespace of `OpUtils.h`: only the IR library uses them, for the
  type inference. `isScalarType` stays public with the other predicates.
  Everything else in `Types.h` is used outside the IR library, and everything
  in `OpUtils.h` is shared by `Ops.cpp` and `OpUtils.cpp`.
- Convert `convert-modelica-to-bmodelica` to `applyFullConversion` with
  patterns, converting the records locally (`record_create`), with a fold of
  `component_get(record_create)`.
- Define `runOnOperation` outside the class in the instantiation, connection
  expansion and flattening passes, as in the others.
- Split `assignment_sides` as `equation_sides` was (`equation_side` +
  `equation_sides`).
- Extend `spatial_distribution` to types other than Real.
- The names of the new passes are proposals.

## Working tree (2026-11-29)

Branch `mscuttari/modelica`, on top of `3c79a468`. `Types.h` and
`Transforms/CMakeLists.txt` are staged and modified again. Among the untracked
files, `MLS.pdf` must not be committed, and `.vscode/launch.json` and
`docs/superpowers/` probably not; `HANDOFF.md` itself is untracked.

To carry the state over with git alone: `git diff --cached --binary >
staged.patch`, `git diff --binary > unstaged.patch` and an archive of the
untracked files (`git ls-files -o --exclude-standard -z | tar czf untracked.tgz
--null -T -`); on the other machine, `git apply --index staged.patch`, then
`git apply unstaged.patch`, then extract the archive.

### Staged

Added (214):

- `include/marco/AST/Modelica/`: `AST.h`, `AlgorithmSection.h`, `Argument.h`, `ArrayConcatenation.h`, `ArrayConstructor.h`, `AssignmentStatement.h`, `BinaryOperation.h`, `BooleanLiteral.h`, `BreakStatement.h`, `Call.h`, `CallEquation.h`, `CallStatement.h`, `Child.h`, `ClassDefinition.h`, `ClassModification.h`, `Colon.h`, `ComponentClause.h`, `ComponentDeclaration.h`, `ComponentReference.h`, `ConnectEquation.h`, `ConstrainingClause.h`, `Description.h`, `ElementModification.h`, `ElementPrefixes.h`, `ElementRedeclaration.h`, `End.h`, `EnumerationLiteral.h`, `EqualityEquation.h`, `Equation.h`, `EquationSection.h`, `Expression.h`, `ExtendsClause.h`, `ExternalClause.h`, `ForEquation.h`, `ForIndex.h`, `ForStatement.h`, `FunctionPartialApplication.h`, `IfEquation.h`, `IfExpression.h`, `IfStatement.h`, `ImportClause.h`, `InheritanceModification.h`, `IntegerLiteral.h`, `MemberAccess.h`, `Modification.h`, `MultipleAssignmentStatement.h`, `Name.h`, `NamedArgument.h`, `Node.h`, `NodeImpl.h`, `OutputList.h`, `Range.h`, `RealLiteral.h`, `ReturnStatement.h`, `Statement.h`, `StoredDefinition.h`, `StringLiteral.h`, `Subscripted.h`, `Time.h`, `TypePrefix.h`, `UnaryOperation.h`, `WhenEquation.h`, `WhenStatement.h`, `WhileStatement.h`
- `include/marco/Codegen/Conversion/ModelicaToBaseModelica/`: `ModelicaToBaseModelica.h`
- `include/marco/Codegen/Lowering/Modelica/`: `AlgorithmSectionLowerer.h`, `ArrayConcatenationLowerer.h`, `ArrayConstructorLowerer.h`, `AssignmentStatementLowerer.h`, `BinaryOperationLowerer.h`, `BreakStatementLowerer.h`, `Bridge.h`, `BridgeInterface.h`, `BuiltinCallLowerer.h`, `CallEquationLowerer.h`, `CallLowerer.h`, `CallStatementLowerer.h`, `ClassLowerer.h`, `ComponentLowerer.h`, `ComponentReferenceLowerer.h`, `ConnectEquationLowerer.h`, `ConstantLowerer.h`, `ElementLowerer.h`, `ElementModificationLowerer.h`, `ElementRedeclarationLowerer.h`, `EndLowerer.h`, `EqualityEquationLowerer.h`, `EquationLowerer.h`, `EquationSectionLowerer.h`, `ExpressionLowerer.h`, `ExtendsClauseLowerer.h`, `ExternalClauseLowerer.h`, `ForEquationLowerer.h`, `ForStatementLowerer.h`, `IfEquationLowerer.h`, `IfExpressionLowerer.h`, `IfStatementLowerer.h`, `ImportClauseLowerer.h`, `InheritanceModificationLowerer.h`, `Lowerer.h`, `LoweringContext.h`, `MemberAccessLowerer.h`, `ModificationLowerer.h`, `RangeLowerer.h`, `ReturnStatementLowerer.h`, `StatementLowerer.h`, `SubscriptedLowerer.h`, `TimeLowerer.h`, `TypeCache.h`, `UnaryOperationLowerer.h`, `WhenEquationLowerer.h`, `WhenStatementLowerer.h`, `WhileStatementLowerer.h`
- `include/marco/Dialect/BaseModelica/Transforms/`: `ReductionOpInterfaceImpl.h`
- `include/marco/Dialect/Modelica/IR/`: `Enums.h`, `Enums.td`
- `include/marco/Dialect/Modelica/Transforms/`: `ConnectionExpansion.h`, `ConversionPreparation.h`, `EquationExpansion.h`, `Flattening.h`, `IfEquationToExpression.h`, `Instantiation.h`
- `include/marco/Frontend/Passes/`: `SingleModelVerifier.h`
- `include/marco/Parser/Modelica/`: `Parser.h`, `StateMachine.h`, `Token.h`
- `lib/AST/Modelica/`: `AlgorithmSection.cpp`, `Argument.cpp`, `ArrayConcatenation.cpp`, `ArrayConstructor.cpp`, `AssignmentStatement.cpp`, `BinaryOperation.cpp`, `BooleanLiteral.cpp`, `BreakStatement.cpp`, `CMakeLists.txt`, `Call.cpp`, `CallEquation.cpp`, `CallStatement.cpp`, `ClassDefinition.cpp`, `ClassModification.cpp`, `Colon.cpp`, `ComponentClause.cpp`, `ComponentDeclaration.cpp`, `ComponentReference.cpp`, `ConnectEquation.cpp`, `ConstrainingClause.cpp`, `Description.cpp`, `ElementModification.cpp`, `ElementPrefixes.cpp`, `ElementRedeclaration.cpp`, `End.cpp`, `EnumerationLiteral.cpp`, `EqualityEquation.cpp`, `Equation.cpp`, `EquationSection.cpp`, `Expression.cpp`, `ExtendsClause.cpp`, `ExternalClause.cpp`, `ForEquation.cpp`, `ForIndex.cpp`, `ForStatement.cpp`, `FunctionPartialApplication.cpp`, `IfEquation.cpp`, `IfExpression.cpp`, `IfStatement.cpp`, `ImportClause.cpp`, `InheritanceModification.cpp`, `IntegerLiteral.cpp`, `MemberAccess.cpp`, `Modification.cpp`, `MultipleAssignmentStatement.cpp`, `Name.cpp`, `NamedArgument.cpp`, `Node.cpp`, `OutputList.cpp`, `Range.cpp`, `RealLiteral.cpp`, `ReturnStatement.cpp`, `Statement.cpp`, `StoredDefinition.cpp`, `StringLiteral.cpp`, `Subscripted.cpp`, `Time.cpp`, `TypePrefix.cpp`, `UnaryOperation.cpp`, `WhenEquation.cpp`, `WhenStatement.cpp`, `WhileStatement.cpp`
- `lib/Codegen/Conversion/ModelicaToBaseModelica/`: `CMakeLists.txt`
- `lib/Codegen/Lowering/BaseModelica/`: `CMakeLists.txt`, `ForEquationLowerer.cpp`, `ForStatementLowerer.cpp`
- `lib/Codegen/Lowering/Modelica/`: `AlgorithmSectionLowerer.cpp`, `BinaryOperationLowerer.cpp`, `BreakStatementLowerer.cpp`, `CMakeLists.txt`, `ConnectEquationLowerer.cpp`, `ConstantLowerer.cpp`, `EndLowerer.cpp`, `ReturnStatementLowerer.cpp`, `StatementLowerer.cpp`, `TimeLowerer.cpp`, `TypeCache.cpp`, `UnaryOperationLowerer.cpp`, `WhenEquationLowerer.cpp`, `WhenStatementLowerer.cpp`, `WhileStatementLowerer.cpp`
- `lib/Dialect/BaseModelica/Transforms/`: `ReductionOpInterfaceImpl.cpp`
- `lib/Dialect/Modelica/IR/`: `Enums.cpp`
- `lib/Frontend/Passes/`: `SingleModelVerifier.cpp`
- `lib/Parser/Modelica/`: `CMakeLists.txt`, `Parser.cpp`, `StateMachine.cpp`, `Token.cpp`

Modified (86):

- `.jenkins/`: `debian-12.Dockerfile`
- `docs/`: `BuildOnLinuxMacOS.md`, `Overview.md`
- `include/marco/AST/BaseModelica/`: `ASTNode.h`, `Constant.h`, `Modification.h`
- `include/marco/Codegen/Conversion/`: `Passes.h`, `Passes.td`
- `include/marco/Codegen/Lowering/BaseModelica/`: `ArrayGeneratorLowerer.h`, `CallLowerer.h`, `ForStatementLowerer.h`, `Lowerer.h`, `OperationLowerer.h`, `Reference.h`, `StandardFunctionLowerer.h`
- `include/marco/Dialect/BaseModelica/IR/`: `Dialect.h`, `OpInterfaces.td`, `Ops.td`, `VariablesDependencyGraph.h`
- `include/marco/Dialect/BaseModelica/Transforms/`: `Passes.td`
- `include/marco/Dialect/Modelica/IR/`: `Attributes.h`, `Attributes.td`, `CMakeLists.txt`, `Dialect.td`, `OpInterfaces.h`, `OpInterfaces.td`, `Ops.h`, `Ops.td`, `Types.h`, `Types.td`
- `include/marco/Dialect/Modelica/Transforms/`: `Passes.h`, `Passes.td`
- `include/marco/Frontend/`: `FrontendActions.h`, `FrontendOptions.h`, `Passes.h`, `Passes.td`
- `include/marco/Lexer/`: `FloatLexer.h`, `IntegerLexer.h`
- `include/marco/Modeling/`: `AccessFunctionConstant.h`, `Matching.h`
- `include/marco/Parser/BaseModelica/`: `Parser.h`, `StateMachine.h`
- `lib/AST/`: `CMakeLists.txt`
- `lib/AST/BaseModelica/`: `ASTNode.cpp`, `IfEquation.cpp`, `Modification.cpp`, `WhenEquation.cpp`
- `lib/Codegen/Conversion/`: `CMakeLists.txt`
- `lib/Codegen/Conversion/BaseModelicaToArith/`: `BaseModelicaToArith.cpp`
- `lib/Codegen/Conversion/BaseModelicaToCF/`: `BaseModelicaToCF.cpp`
- `lib/Codegen/Lowering/`: `CMakeLists.txt`
- `lib/Dialect/BaseModelica/IR/`: `Attributes.cpp`, `Dialect.cpp`, `Ops.cpp`, `VariablesDependencyGraph.cpp`
- `lib/Dialect/BaseModelica/Transforms/`: `AllInterfaces.cpp`, `CMakeLists.txt`, `CallCSE.cpp`, `DerivableOpInterfaceImpl.cpp`, `EquationExpressionOpInterfaceImpl.cpp`, `Matching.cpp`, `ModelAlgorithmConversion.cpp`, `PureFunctionInlining.cpp`, `ReadOnlyVariablesPropagation.cpp`, `RecordInlining.cpp`, `RungeKutta.cpp`, `SingleValuedInductionElimination.cpp`, `VariablesPromotion.cpp`
- `lib/Dialect/Modelica/IR/`: `CMakeLists.txt`, `Dialect.cpp`
- `lib/Dialect/Modelica/Transforms/`: `CMakeLists.txt`
- `lib/Frontend/`: `CMakeLists.txt`, `CompilerInstance.cpp`, `CompilerInvocation.cpp`, `DiagnosticHandler.cpp`, `ExecuteCompilerInvocation.cpp`, `FrontendActions.cpp`
- `lib/Frontend/Passes/`: `AggressiveLICM.cpp`
- `lib/IO/`: `InputFile.cpp`
- `lib/Modeling/`: `AccessFunction.cpp`, `AccessFunctionConstant.cpp`, `LocalMatchingSolutionsVAF.cpp`
- `lib/Parser/`: `CMakeLists.txt`
- `lib/Parser/BaseModelica/`: `Parser.cpp`, `StateMachine.cpp`
- `tool/marco-opt/`: `marco-opt.cpp`

Deleted (6):

- `.jenkins/`: `install_openmodelica.sh`, `version_openmodelica.txt`
- `docs/`: `OMC.md`, `TestCases.md`
- `lib/Codegen/Lowering/`: `ForEquationLowerer.cpp`, `ForStatementLowerer.cpp`

Renamed (38):

- `lib/Codegen/Lowering/AlgorithmLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/AlgorithmLowerer.cpp`
- `lib/Codegen/Lowering/ArrayGeneratorLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ArrayGeneratorLowerer.cpp`
- `lib/Codegen/Lowering/AssignmentStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/AssignmentStatementLowerer.cpp`
- `lib/Codegen/Lowering/BreakStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/BreakStatementLowerer.cpp`
- `lib/Codegen/Lowering/Bridge.cpp` → `lib/Codegen/Lowering/BaseModelica/Bridge.cpp`
- `lib/Codegen/Lowering/CallEquationLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/CallEquationLowerer.cpp`
- `lib/Codegen/Lowering/CallLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/CallLowerer.cpp`
- `lib/Codegen/Lowering/CallStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/CallStatementLowerer.cpp`
- `lib/Codegen/Lowering/ClassDependencyGraph.cpp` → `lib/Codegen/Lowering/BaseModelica/ClassDependencyGraph.cpp`
- `lib/Codegen/Lowering/ClassLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ClassLowerer.cpp`
- `lib/Codegen/Lowering/ClassPath.cpp` → `lib/Codegen/Lowering/BaseModelica/ClassPath.cpp`
- `lib/Codegen/Lowering/ComponentReferenceLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ComponentReferenceLowerer.cpp`
- `lib/Codegen/Lowering/ConstantLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ConstantLowerer.cpp`
- `lib/Codegen/Lowering/EqualityEquationLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/EqualityEquationLowerer.cpp`
- `lib/Codegen/Lowering/EquationLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/EquationLowerer.cpp`
- `lib/Codegen/Lowering/EquationSectionLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/EquationSectionLowerer.cpp`
- `lib/Codegen/Lowering/ExpressionLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ExpressionLowerer.cpp`
- `lib/Codegen/Lowering/IfEquationLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/IfEquationLowerer.cpp`
- `lib/Codegen/Lowering/IfStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/IfStatementLowerer.cpp`
- `lib/Codegen/Lowering/Lowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/Lowerer.cpp`
- `lib/Codegen/Lowering/LoweringContext.cpp` → `lib/Codegen/Lowering/BaseModelica/LoweringContext.cpp`
- `lib/Codegen/Lowering/ModelLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ModelLowerer.cpp`
- `lib/Codegen/Lowering/OperationLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/OperationLowerer.cpp`
- `lib/Codegen/Lowering/PackageLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/PackageLowerer.cpp`
- `lib/Codegen/Lowering/PartialDerFunctionLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/PartialDerFunctionLowerer.cpp`
- `lib/Codegen/Lowering/RecordLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/RecordLowerer.cpp`
- `lib/Codegen/Lowering/Reference.cpp` → `lib/Codegen/Lowering/BaseModelica/Reference.cpp`
- `lib/Codegen/Lowering/Results.cpp` → `lib/Codegen/Lowering/BaseModelica/Results.cpp`
- `lib/Codegen/Lowering/ReturnStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/ReturnStatementLowerer.cpp`
- `lib/Codegen/Lowering/ScopedSymbolTable.cpp` → `lib/Codegen/Lowering/BaseModelica/ScopedSymbolTable.cpp`
- `lib/Codegen/Lowering/StandardFunctionLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/StandardFunctionLowerer.cpp`
- `lib/Codegen/Lowering/StatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/StatementLowerer.cpp`
- `lib/Codegen/Lowering/SubscriptLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/SubscriptLowerer.cpp`
- `lib/Codegen/Lowering/Symbol.cpp` → `lib/Codegen/Lowering/BaseModelica/Symbol.cpp`
- `lib/Codegen/Lowering/TupleLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/TupleLowerer.cpp`
- `lib/Codegen/Lowering/WhenEquationLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/WhenEquationLowerer.cpp`
- `lib/Codegen/Lowering/WhenStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/WhenStatementLowerer.cpp`
- `lib/Codegen/Lowering/WhileStatementLowerer.cpp` → `lib/Codegen/Lowering/BaseModelica/WhileStatementLowerer.cpp`

### Unstaged (tracked files)

Modified (75):

- `./`: `.gitignore`, `README.md`
- `include/marco/Dialect/Modelica/IR/`: `Types.h`
- `lib/Dialect/Modelica/IR/`: `Attributes.cpp`, `Ops.cpp`, `Types.cpp`
- `lib/Dialect/Modelica/Transforms/`: `CMakeLists.txt`
- `lib/Modeling/`: `MCIM.cpp`
- `test/`: `lit.cfg.py`
- `test/Codegen/Conversion/BaseModelicaToArith/`: `range_size.mlir`
- `test/Codegen/Conversion/BaseModelicaToCF/`: `if.mlir`, `while.mlir`
- `test/Dialect/BaseModelica/Transforms/Canonicalization/Folding/range/`: `range.size.mlir`
- `test/Dialect/BaseModelica/Transforms/PureFunctionInlining/`: `default-input-value.mlir`
- `test/Dialect/BaseModelica/Transforms/ReadOnlyVariablesPropagation/`: `array-variable.mlir`, `ignored-variables.mlir`, `scalar-variable.mlir`
- `test/Dialect/BaseModelica/Transforms/RecordInlining/`: `call.mlir`, `component-get.mlir`, `variable-set.mlir`
- `test/Driver/`: `emit-assembly.mlir`, `emit-llvm.mlir`, `emit-mlir-llvm.mlir`, `emit-mlir-modelica.mo`
- `test/Frontend/Actions/`: `emit-assembly.mlir`, `emit-ast.mo`, `emit-llvm.mlir`, `emit-mlir-llvm.mlir`, `emit-mlir-modelica.mo`
- `test/Simulation/euler-forward/`: `accesses-depending-on-indices.mo`, `algorithm-inside-model.mo`, `cycle-with-array-and-scalar-equations.mo`, `cycle-with-bifurcation.mo`, `cycle-with-derivative.mo`, `cycle-with-multiple-dependencies.mo`, `cycle-with-scalar-explicit-equations.mo`, `cycle-with-vectorized-explicit-equations.mo`, `equation-with-induction-variable-in-expression.mo`, `function-multiple-results.mo`, `function-output-should-not-affect-input.mo`, `inline-if.mo`, `record-construction.mo`, `record-inline-function.mo`, `record-subscripts.mo`, `simple-first-order.mo`, `time-usage.mo`
- `test/Simulation/external-function/`: `array-argument.mo`, `array-output-as-argument.mo`, `scalar-arguments-and-result.mo`, `scalar-output-as-argument.mo`
- `test/Simulation/ida/`: `array-variables-substitution.mo`, `cycle-with-all-implicit-equations.mo`, `cycle-with-implicit-equation.mo`, `der-function-call.mo`, `derivative-and-state-same-equation.mo`, `equation-with-induction-in-expression.mo`, `function-call.mo`, `implicit-equation.mo`, `implicit-kepler.mo`, `multidimensional-array.mo`, `no-equations-handled.mo`, `robertson.mo`, `scalar-variables-substitution.mo`, `time-usage.mo`
- `test/Simulation/runge-kutta/`: `euler-backward.mo`, `euler-forward.mo`, `heun-euler.mo`, `rk4.mo`
- `unittest/`: `CMakeLists.txt`
- `unittest/Lexer/`: `FloatLexer.cpp`, `IntegerLexer.cpp`
- `unittest/Modeling/`: `AccessFunction.cpp`, `LocalMatchingSolutionsVAF.cpp`, `MCIM.cpp`
- `unittest/Parser/`: `CMakeLists.txt`

Deleted (150):

- `test/Codegen/Lowering/array/`: `from-elements-with-mixed-types.mo`, `from-elements-with-same-type.mo`
- `test/Codegen/Lowering/built-in-function/`: `abs.mo`, `acos.mo`, `asin.mo`, `assert.mo`, `atan.mo`, `atan2.mo`, `ceil.mo`, `cos.mo`, `cosh.mo`, `diagonal.mo`, `div.mo`, `exp.mo`, `floor.mo`, `identity.mo`, `integer.mo`, `linspace.mo`, `log.mo`, `log10.mo`, `max-array.mo`, `max-reduction.mo`, `max-scalars.mo`, `min-array.mo`, `min-reduction.mo`, `min-scalars.mo`, `mod.mo`, `ndims.mo`, `ones.mo`, `product-array.mo`, `product-reduction.mo`, `rem.mo`, `sign.mo`, `sin.mo`, `sinh.mo`, `size.mo`, `sqrt.mo`, `sum-array.mo`, `sum-reduction.mo`, `symmetric.mo`, `tan.mo`, `tanh.mo`, `transpose.mo`, `zeros.mo`
- `test/Codegen/Lowering/component-reference/`: `array-variable.mo`, `scalar-variable.mo`, `subview.mo`
- `test/Codegen/Lowering/equation/`: `inline-if.mo`
- `test/Codegen/Lowering/errors/`: `built-in-function.mo`, `function.mo`, `record-component.mo`, `type-boolean.mo`, `type-integer.mo`, `type-real.mo`, `type-record.mo`, `variable-for.mo`, `variable-function.mo`, `variable-model.mo`
- `test/Codegen/Lowering/external-function/`: `array-argument.mo`, `array-output-as-argument.mo`, `array-result.mo`, `explicit-function-call.mo`, `implicit-function-call.mo`, `scalar-output-as-argument.mo`, `unordered-arguments.mo`
- `test/Codegen/Lowering/model/`: `array-variable-record.mo`, `array-variable-with-binding-equation-arrayconst.mo`, `array-variable-with-binding-equation-arrayfor.mo`, `array-variable-with-binding-equation-arraygen.mo`, `array-variable-with-scalar-start.mo`, `constant.mo`, `empty-model.mo`, `parameter.mo`, `scalar-variable-record.mo`, `scalar-variable-with-binding-equation.mo`, `scalar-variable-with-fixed-start.mo`, `scalar-variable-with-non-fixed-start.mo`
- `test/Codegen/Lowering/operation/`: `add-arrays.mo`, `add-ew-array-scalar.mo`, `add-ew-arrays.mo`, `add-ew-scalar-array.mo`, `add-ew-scalars.mo`, `add-scalars.mo`, `div-array-scalar.mo`, `div-ew-array-scalar.mo`, `div-ew-scalar-array.mo`, `div-ew-scalars.mo`, `div-scalars.mo`, `mul-1d-array-2d-array.mo`, `mul-1d-arrays.mo`, `mul-2d-array-1d-array.mo`, `mul-2d-arrays.mo`, `mul-ew-array-scalar.mo`, `mul-ew-arrays.mo`, `mul-ew-scalar-array.mo`, `mul-ew-scalars.mo`, `mul-scalar-array.mo`, `mul-scalars.mo`, `neg-array.mo`, `neg-scalar.mo`, `pow-2d-array-scalar.mo`, `pow-ew-array-scalar.mo`, `pow-ew-scalar-array.mo`, `pow-ew-scalars.mo`, `pow-scalars.mo`, `sub-arrays.mo`, `sub-ew-array-scalar.mo`, `sub-ew-arrays.mo`, `sub-ew-scalar-array.mo`, `sub-ew-scalars.mo`, `sub-scalars.mo`
- `test/Codegen/Lowering/record/`: `array-components.mo`, `array-variable-get-array-component.mo`, `array-variable-get-scalar-component.mo`, `array-variable-get-subscripted-array-component.mo`, `array-variable-set-array-component.mo`, `array-variable-set-scalar-component.mo`, `array-variable-set-subscripted-array-component.mo`, `array-variable-with-component-start-attribute.mo`, `empty-record.mo`, `scalar-components.mo`, `scalar-variable-get-array-component.mo`, `scalar-variable-get-scalar-component.mo`, `scalar-variable-set-array-component.mo`, `scalar-variable-set-scalar-component.mo`, `scalar-variable-with-component-start-attribute.mo`, `subscripted-array-variable-get-array-component.mo`, `subscripted-array-variable-get-scalar-component.mo`, `subscripted-array-variable-set-array-component.mo`, `subscripted-array-variable-set-scalar-component.mo`
- `test/Codegen/Lowering/standard-function/`: `assignment.mo`, `input-member.mo`, `output-member.mo`, `protected-member.mo`
- `test/Codegen/Lowering/statement/`: `if-else-statement.mo`, `if-elseif-else-statement.mo`, `if-elseif-statement.mo`, `if-statement.mo`
- `test/Driver/`: `emit-assembly.mo`, `emit-ast.mo`, `emit-llvm.mo`, `emit-mlir-llvm.mo`, `emit-mlir-modelica.mlir`
- `test/Frontend/Actions/`: `emit-assembly.mo`, `emit-llvm.mo`, `emit-mlir-llvm.mo`, `emit-mlir-modelica.mlir`
- `test/Integration/OMC/`: `lit.local.cfg`, `no-extra-args.mo`, `no-scalarize.mo`

### Untracked (413)

- `./`: `HANDOFF.md`, `MLS.pdf`
- `.vscode/`: `launch.json`
- `docs/superpowers/plans/`: `2026-11-15-array-aware-connection-expansion.md`
- `docs/superpowers/specs/`: `2026-11-15-array-aware-connection-expansion-design.md`
- `include/marco/Codegen/Lowering/Modelica/`: `ClassTree.h`
- `include/marco/Dialect/Modelica/IR/`: `ConstantFolding.h`, `OpUtils.h`
- `include/marco/Dialect/Modelica/Transforms/`: `ExpressionInterpreter.h`, `ParameterEvaluator.h`
- `include/marco/Dialect/Modelica/Transforms/ConnectionExpansion/`: `AccessFunctionUtils.h`, `ConnectionEquations.h`, `ConnectionGraph.h`
- `include/marco/Dialect/Modelica/Transforms/Instantiation/`: `InstanceTree.h`, `Instantiator.h`
- `lib/Codegen/Conversion/ModelicaToBaseModelica/`: `ModelicaToBaseModelica.cpp`
- `lib/Codegen/Lowering/Modelica/`: `ArrayConcatenationLowerer.cpp`, `ArrayConstructorLowerer.cpp`, `AssignmentStatementLowerer.cpp`, `Bridge.cpp`, `BuiltinCallLowerer.cpp`, `CallEquationLowerer.cpp`, `CallLowerer.cpp`, `CallStatementLowerer.cpp`, `ClassLowerer.cpp`, `ClassTree.cpp`, `ComponentLowerer.cpp`, `ComponentReferenceLowerer.cpp`, `ElementLowerer.cpp`, `ElementModificationLowerer.cpp`, `ElementRedeclarationLowerer.cpp`, `EqualityEquationLowerer.cpp`, `EquationLowerer.cpp`, `EquationSectionLowerer.cpp`, `ExpressionLowerer.cpp`, `ExtendsClauseLowerer.cpp`, `ExternalClauseLowerer.cpp`, `ForEquationLowerer.cpp`, `ForStatementLowerer.cpp`, `IfEquationLowerer.cpp`, `IfExpressionLowerer.cpp`, `IfStatementLowerer.cpp`, `ImportClauseLowerer.cpp`, `InheritanceModificationLowerer.cpp`, `Lowerer.cpp`, `LoweringContext.cpp`, `MemberAccessLowerer.cpp`, `ModificationLowerer.cpp`, `RangeLowerer.cpp`, `SubscriptedLowerer.cpp`, `Types.cpp`
- `lib/Dialect/Modelica/IR/`: `ConstantFolding.cpp`, `OpUtils.cpp`
- `lib/Dialect/Modelica/Transforms/`: `ConnectionExpansion.cpp`, `ConversionPreparation.cpp`, `EquationExpansion.cpp`, `ExpressionInterpreter.cpp`, `Flattening.cpp`, `IfEquationToExpression.cpp`, `Instantiation.cpp`, `ParameterEvaluator.cpp`
- `lib/Dialect/Modelica/Transforms/ConnectionExpansion/`: `AccessFunctionUtils.cpp`, `ConnectionEquations.cpp`, `ConnectionGraph.cpp`
- `lib/Dialect/Modelica/Transforms/Instantiation/`: `Expressions.cpp`, `InstanceTree.cpp`, `Lookup.cpp`, `Model.cpp`
- `test/Codegen/Conversion/BaseModelicaToCF/`: `break-outside-loop.mlir`
- `test/Codegen/Conversion/ModelicaToBaseModelica/`: `enumeration-indices.mlir`, `equations.mlir`, `expressions.mlir`, `functions.mlir`, `invalid.mlir`, `nested-record-arrays.mlir`, `record-arrays.mlir`, `records.mlir`, `variables.mlir`
- `test/Codegen/Lowering/array/`: `from-elements-with-mixed-types.bmo`, `from-elements-with-same-type.bmo`
- `test/Codegen/Lowering/built-in-function/`: `abs.bmo`, `acos.bmo`, `asin.bmo`, `assert.bmo`, `atan.bmo`, `atan2.bmo`, `ceil.bmo`, `cos.bmo`, `cosh.bmo`, `diagonal.bmo`, `div.bmo`, `exp.bmo`, `floor.bmo`, `identity.bmo`, `integer.bmo`, `linspace.bmo`, `log.bmo`, `log10.bmo`, `max-array.bmo`, `max-reduction.bmo`, `max-scalars.bmo`, `min-array.bmo`, `min-reduction.bmo`, `min-scalars.bmo`, `mod.bmo`, `ndims.bmo`, `ones.bmo`, `product-array.bmo`, `product-reduction.bmo`, `rem.bmo`, `sign.bmo`, `sin.bmo`, `sinh.bmo`, `size.bmo`, `sqrt.bmo`, `sum-array.bmo`, `sum-reduction.bmo`, `symmetric.bmo`, `tan.bmo`, `tanh.bmo`, `transpose.bmo`, `zeros.bmo`
- `test/Codegen/Lowering/component-reference/`: `array-variable.bmo`, `member-subscripts.mo`, `scalar-variable.bmo`, `subview.bmo`
- `test/Codegen/Lowering/equation/`: `inline-if.bmo`
- `test/Codegen/Lowering/errors/`: `built-in-function.bmo`, `function.bmo`, `invalid-annotation.bmo`, `invalid-declaration.bmo`, `invalid-expression.bmo`, `invalid-for-statement.bmo`, `invalid-iteration.bmo`, `invalid-literal.bmo`, `invalid-statement.bmo`, `record-component.bmo`, `type-boolean.bmo`, `type-integer.bmo`, `type-real.bmo`, `type-record.bmo`, `unsupported-equation.bmo`, `variable-for.bmo`, `variable-function.bmo`, `variable-model.bmo`
- `test/Codegen/Lowering/external-function/`: `array-argument.bmo`, `array-output-as-argument.bmo`, `array-result.bmo`, `explicit-function-call.bmo`, `implicit-function-call.bmo`, `scalar-output-as-argument.bmo`, `unordered-arguments.bmo`
- `test/Codegen/Lowering/model/`: `array-variable-record.bmo`, `array-variable-with-binding-equation-arrayconst.bmo`, `array-variable-with-binding-equation-arrayfor.bmo`, `array-variable-with-binding-equation-arraygen.bmo`, `array-variable-with-scalar-start.bmo`, `constant.bmo`, `empty-model.bmo`, `parameter.bmo`, `scalar-variable-record.bmo`, `scalar-variable-with-binding-equation.bmo`, `scalar-variable-with-fixed-start.bmo`, `scalar-variable-with-non-fixed-start.bmo`
- `test/Codegen/Lowering/operation/`: `add-arrays.bmo`, `add-ew-array-scalar.bmo`, `add-ew-arrays.bmo`, `add-ew-scalar-array.bmo`, `add-ew-scalars.bmo`, `add-scalars.bmo`, `div-array-scalar.bmo`, `div-ew-array-scalar.bmo`, `div-ew-scalar-array.bmo`, `div-ew-scalars.bmo`, `div-scalars.bmo`, `mul-1d-array-2d-array.bmo`, `mul-1d-arrays.bmo`, `mul-2d-array-1d-array.bmo`, `mul-2d-arrays.bmo`, `mul-ew-array-scalar.bmo`, `mul-ew-arrays.bmo`, `mul-ew-scalar-array.bmo`, `mul-ew-scalars.bmo`, `mul-scalar-array.bmo`, `mul-scalars.bmo`, `neg-array.bmo`, `neg-scalar.bmo`, `pow-2d-array-scalar.bmo`, `pow-ew-array-scalar.bmo`, `pow-ew-scalar-array.bmo`, `pow-ew-scalars.bmo`, `pow-scalars.bmo`, `sub-arrays.bmo`, `sub-ew-array-scalar.bmo`, `sub-ew-arrays.bmo`, `sub-ew-scalar-array.bmo`, `sub-ew-scalars.bmo`, `sub-scalars.bmo`, `valid-operands.bmo`
- `test/Codegen/Lowering/operator-record/`: `overloaded-operators.mo`
- `test/Codegen/Lowering/record/`: `array-components.bmo`, `array-variable-get-array-component.bmo`, `array-variable-get-scalar-component.bmo`, `array-variable-get-subscripted-array-component.bmo`, `array-variable-set-array-component.bmo`, `array-variable-set-scalar-component.bmo`, `array-variable-set-subscripted-array-component.bmo`, `array-variable-with-component-start-attribute.bmo`, `empty-record.bmo`, `scalar-components.bmo`, `scalar-variable-get-array-component.bmo`, `scalar-variable-get-scalar-component.bmo`, `scalar-variable-set-array-component.bmo`, `scalar-variable-set-scalar-component.bmo`, `scalar-variable-with-component-start-attribute.bmo`, `subscripted-array-variable-get-array-component.bmo`, `subscripted-array-variable-get-scalar-component.bmo`, `subscripted-array-variable-set-array-component.bmo`, `subscripted-array-variable-set-scalar-component.bmo`
- `test/Codegen/Lowering/standard-function/`: `assignment.bmo`, `input-member.bmo`, `output-member.bmo`, `protected-member.bmo`
- `test/Codegen/Lowering/statement/`: `if-else-statement.bmo`, `if-elseif-else-statement.bmo`, `if-elseif-statement.bmo`, `if-statement.bmo`
- `test/Dialect/BaseModelica/IR/`: `dynamic-extract.mlir`, `invalid-default-values.mlir`, `invalid-statements.mlir`, `range-round-trip.mlir`, `variable-get-cse.mlir`
- `test/Dialect/BaseModelica/Transforms/ExplicitCastInsertion/`: `call-default-arguments.mlir`
- `test/Dialect/BaseModelica/Transforms/Matching/`: `whole-array-access-invalid.mlir`, `whole-array-access.mlir`
- `test/Dialect/BaseModelica/Transforms/ModelAlgorithmConversion/`: `time.mlir`
- `test/Dialect/BaseModelica/Transforms/PureFunctionInlining/`: `default-value-order.mlir`
- `test/Dialect/BaseModelica/Transforms/ReadOnlyVariablesPropagation/`: `binding-dependencies.mlir`, `different-type.mlir`
- `test/Dialect/BaseModelica/Transforms/SingleValuedInductionElimination/`: `matched-equation.mlir`
- `test/Dialect/BaseModelica/Transforms/VariablesPromotion/`: `detected-sccs.mlir`
- `test/Dialect/Modelica/IR/`: `attributes.mlir`, `invalid-elements.mlir`, `invalid-equations.mlir`, `invalid-instances.mlir`, `invalid-records.mlir`, `invalid-references.mlir`, `invalid.mlir`, `types.mlir`
- `test/Dialect/Modelica/IR/Operations/`: `arithmetic.mlir`, `arrays.mlir`, `builtins.mlir`, `classes.mlir`, `equations.mlir`, `instances.mlir`, `iterators.mlir`, `references.mlir`, `relational-logical.mlir`, `statements.mlir`
- `test/Dialect/Modelica/Transforms/Canonicalization/`: `constant-placement.mlir`, `folding.mlir`
- `test/Dialect/Modelica/Transforms/ConnectionExpansion/`: `arrays.mlir`, `chain.mlir`, `cycle.mlir`, `dependent-slice.mlir`, `empty-range.mlir`, `empty-slice.mlir`, `grid.mlir`, `inside-outside.mlir`, `junction.mlir`, `many-signals.mlir`, `nesting-error.mlir`, `non-affine-error.mlir`, `not-instantiated-error.mlir`, `scaling.mlir`, `self-chain.mlir`, `signals.mlir`, `triangular.mlir`, `unconnected.mlir`
- `test/Dialect/Modelica/Transforms/ConversionPreparation/`: `removal.mlir`
- `test/Dialect/Modelica/Transforms/EquationExpansion/`: `for-equations.mlir`, `if-equations.mlir`, `invalid.mlir`
- `test/Dialect/Modelica/Transforms/Flattening/`: `arrays.mlir`, `record-values.mlir`, `records-invalid.mlir`, `records.mlir`, `references.mlir`
- `test/Dialect/Modelica/Transforms/IfEquationToExpression/`: `invalid.mlir`, `merge.mlir`
- `test/Dialect/Modelica/Transforms/Instantiation/`: `arrays.mlir`, `conditional.mlir`, `connections.mlir`, `functions.mlir`, `inheritance.mlir`, `inner-outer.mlir`, `invalid.mlir`, `no-model.mlir`, `record-elements.mlir`, `records.mlir`, `redeclarations.mlir`
- `test/Driver/`: `emit-assembly.bmo`, `emit-ast.bmo`, `emit-llvm.bmo`, `emit-mlir-bmodelica.bmo`, `emit-mlir-bmodelica.mlir`, `emit-mlir-llvm.bmo`, `mixed-languages.mo`
- `test/Frontend/Actions/`: `cyclic-default-values.mo`, `emit-assembly.bmo`, `emit-ast.bmo`, `emit-llvm.bmo`, `emit-mlir-bmodelica-native.mo`, `emit-mlir-bmodelica.bmo`, `emit-mlir-bmodelica.mlir`, `emit-mlir-llvm.bmo`, `failure-exit-code.mo`, `missing-expression.bmo`, `mixed-languages.mo`, `multiple-base-modelica-files.bmo`, `multiple-base-modelica-models.bmo`
- `test/Frontend/Passes/AggressiveLICM/`: `memory-effects.mlir`
- `test/Simulation/euler-forward/`: `accesses-depending-on-indices.bmo`, `algorithm-array-copy.bmo`, `algorithm-array-copy.mo`, `algorithm-inside-model.bmo`, `control-flow-statements.bmo`, `control-flow-statements.mo`, `cycle-with-array-and-scalar-equations.bmo`, `cycle-with-bifurcation.bmo`, `cycle-with-derivative.bmo`, `cycle-with-multiple-dependencies.bmo`, `cycle-with-scalar-explicit-equations.bmo`, `cycle-with-vectorized-explicit-equations.bmo`, `enumeration-indices.mo`, `equation-with-induction-variable-in-expression.bmo`, `for-statements.bmo`, `function-default-value-order.mo`, `function-multiple-results.bmo`, `function-output-should-not-affect-input.bmo`, `inline-if.bmo`, `optimized-algorithms.bmo`, `optimized-algorithms.mo`, `optimized-parameters.bmo`, `product-matched-element.bmo`, `product-matched-element.mo`, `record-array-components.mo`, `record-arrays.mo`, `record-bindings.mo`, `record-construction.bmo`, `record-elements.mo`, `record-equations.mo`, `record-functions.mo`, `record-inline-function.bmo`, `record-nested-arrays.mo`, `record-operators.mo`, `record-subscripts.bmo`, `simple-first-order.bmo`, `sum-matched-element.bmo`, `sum-matched-element.mo`, `time-usage.bmo`
- `test/Simulation/external-function/`: `array-argument.bmo`, `array-output-as-argument.bmo`, `scalar-arguments-and-result.bmo`, `scalar-output-as-argument.bmo`
- `test/Simulation/ida/`: `algorithm-time-usage.bmo`, `algorithm-time-usage.mo`, `array-variables-substitution.bmo`, `cycle-with-all-implicit-equations.bmo`, `cycle-with-implicit-equation.bmo`, `der-function-call.bmo`, `derivative-and-state-same-equation.bmo`, `equation-with-induction-in-expression.bmo`, `flow-junction.mo`, `function-call.bmo`, `implicit-equation.bmo`, `implicit-kepler.bmo`, `multidimensional-array.bmo`, `native-frontend.mo`, `no-equations-handled.bmo`, `parallel-resistors.mo`, `product-matched-element.bmo`, `product-matched-element.mo`, `reductions.bmo`, `reductions.mo`, `robertson.bmo`, `scalar-variables-substitution.bmo`, `sum-matched-element.bmo`, `sum-matched-element.mo`, `time-usage.bmo`
- `test/Simulation/runge-kutta/`: `cash-karp.bmo`, `cash-karp.mo`, `euler-backward.bmo`, `euler-forward.bmo`, `heun-euler.bmo`, `rk4-algebraic.bmo`, `rk4-algebraic.mo`, `rk4-coupled.bmo`, `rk4-coupled.mo`, `rk4-time.bmo`, `rk4.bmo`
- `unittest/Codegen/`: `CMakeLists.txt`
- `unittest/Codegen/Lowering/`: `CMakeLists.txt`
- `unittest/Codegen/Lowering/Modelica/`: `CMakeLists.txt`, `Lowerer.cpp`
- `unittest/Dialect/`: `CMakeLists.txt`
- `unittest/Dialect/Modelica/`: `CMakeLists.txt`, `ConnectionEquations.cpp`, `ConnectionGraph.cpp`
- `unittest/Parser/Modelica/`: `CMakeLists.txt`, `Common.h`, `Lexer.cpp`, `Parser.cpp`
