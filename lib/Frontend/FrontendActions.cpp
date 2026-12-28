#include "marco/Frontend/FrontendActions.h"
#include "marco/Codegen/Conversion/Passes.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/BaseModelica/Transforms/AllInterfaces.h"
#include "marco/Dialect/BaseModelica/Transforms/DerivativesMaterialization.h"
#include "marco/Dialect/BaseModelica/Transforms/Passes.h"
#include "marco/Dialect/IDA/IR/Dialect.h"
#include "marco/Dialect/KINSOL/IR/Dialect.h"
#include "marco/Dialect/Modelica/IR/Dialect.h"
#include "marco/Dialect/Modelica/Transforms/Passes.h"
#include "marco/Dialect/Modeling/IR/Dialect.h"
#include "marco/Dialect/Runtime/IR/Dialect.h"
#include "marco/Dialect/Runtime/Transforms/AllInterfaces.h"
#include "marco/Dialect/Runtime/Transforms/Passes.h"
#include "marco/Frontend/CompilerInstance.h"
#include "marco/Frontend/Instrumentation/VerificationModelEmitter.h"
#include "marco/Frontend/Passes.h"
#include "marco/Import/BaseModelica/Bridge.h"
#include "marco/Import/Modelica/Bridge.h"
#include "marco/Parser/BaseModelica/Parser.h"
#include "marco/Parser/Modelica/Parser.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/LegalizeForExport.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/Bitcode/BitcodeWriterPass.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRPrinter/IRPrintingPasses.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/TargetParser/Host.h"

using namespace ::marco;
using namespace ::marco::frontend;
using namespace ::marco::io;

//===---------------------------------------------------------------------===//
// Utility functions
//===---------------------------------------------------------------------===//

static llvm::CodeGenOptLevel
mapOptimizationLevelToCodeGenLevel(llvm::OptimizationLevel level, bool debug) {
  if (level == llvm::OptimizationLevel::O0) {
    return llvm::CodeGenOptLevel::None;
  }

  if (debug || level == llvm::OptimizationLevel::O1) {
    return llvm::CodeGenOptLevel::Less;
  }

  if (level == llvm::OptimizationLevel::O2 ||
      level == llvm::OptimizationLevel::Os ||
      level == llvm::OptimizationLevel::Oz) {
    return llvm::CodeGenOptLevel::Default;
  }

  assert(level == llvm::OptimizationLevel::O3);
  return llvm::CodeGenOptLevel::Aggressive;
}

namespace marco::frontend {
ASTAction::ASTAction(ASTActionKind action) : action(action) {}

bool ASTAction::beginSourceFilesAction() {
  auto &diags = getInstance().getDiagnostics();

  for (const InputFile &input : getCurrentInputs()) {
    switch (input.getKind().getLanguage()) {
    case Language::Modelica:
      if (!parseModelica(input)) {
        return false;
      }

      break;

    case Language::BaseModelica:
      if (!parseBaseModelica(input)) {
        return false;
      }

      break;

    default:
      diags.Report(diags.getCustomDiagID(
          clang::DiagnosticsEngine::Fatal,
          "Invalid input type: '%0' is neither a Modelica nor a Base Modelica "
          "file"))
          << input.getFile();

      return false;
    }
  }

  return true;
}

std::unique_ptr<ast::modelica::StoredDefinition>
ASTAction::parseStoredDefinition(const InputFile &input) {
  CompilerInstance &ci = getInstance();
  auto &diags = ci.getDiagnostics();
  auto sourceFile = loadSourceFile(input);

  if (!sourceFile) {
    return nullptr;
  }

  parser::modelica::Parser parser(diags, ci.getSourceManager(), sourceFile);
  return parser.parseStoredDefinition();
}

const ast::modelica::StoredDefinition *
ASTAction::loadLibraryFile(llvm::StringRef file) {
  auto definition =
      parseStoredDefinition(InputFile(file, InputKind(Language::Modelica)));

  if (!definition) {
    return nullptr;
  }

  libraryASTs.push_back(std::move(definition));
  return libraryASTs.back().get();
}

bool ASTAction::parseModelica(const InputFile &input) {
  auto file = parseStoredDefinition(input);

  if (!file) {
    return false;
  }

  // The files with a within-clause must be added after the ones defining the
  // enclosing packages. The files with the same depth keep the input order.
  auto getDepth = [](const ast::modelica::StoredDefinition &definition) {
    const auto &within = definition.getWithin();
    return within ? within->parts.size() : 0;
  };

  auto *position = llvm::partition_point(modelicaASTs, [&](const auto &other) {
    return getDepth(*other) <= getDepth(*file);
  });

  modelicaASTs.insert(position, std::move(file));
  return true;
}

bool ASTAction::parseBaseModelica(const InputFile &input) {
  CompilerInstance &ci = getInstance();
  auto &diags = ci.getDiagnostics();

  if (baseModelicaAST) {
    diags.Report(diags.getCustomDiagID(
        clang::DiagnosticsEngine::Fatal,
        "Invalid input: '%0' can't be added, as at most one Base Modelica "
        "file is allowed"))
        << input.getFile();

    return false;
  }

  auto sourceFile = loadSourceFile(input);

  if (!sourceFile) {
    return false;
  }

  parser::bmodelica::Parser parser(diags, ci.getSourceManager(), sourceFile);
  auto cls = parser.parseRoot();

  if (!cls.has_value()) {
    return false;
  }

  baseModelicaAST.reset((*cls).release()->cast<ast::bmodelica::Root>());

  // Base Modelica code encloses the classes in a single top-level package,
  // which is removed.
  auto classes = baseModelicaAST->getInnerClasses();

  if (classes.size() == 1 && classes[0]->isa<ast::bmodelica::Package>()) {
    auto *package = classes[0]->cast<ast::bmodelica::Package>();

    auto newRoot =
        std::make_unique<ast::bmodelica::Root>(baseModelicaAST->getLocation());

    newRoot->setInnerClasses(package->getInnerClasses());
    baseModelicaAST = std::move(newRoot);
  }

  return true;
}

std::shared_ptr<SourceFile> ASTAction::loadSourceFile(const InputFile &input) {
  CompilerInstance &ci = getInstance();
  auto &diags = ci.getDiagnostics();
  auto &fileManager = ci.getFileManager();
  llvm::StringRef inputFile = input.getFile();

  auto reportError = [&](std::error_code errorCode) {
    if (inputFile != "-") {
      diags.Report(clang::diag::err_fe_error_reading)
          << inputFile << errorCode.message();
    } else {
      diags.Report(clang::diag::err_fe_error_reading_stdin)
          << errorCode.message();
    }
  };

  auto fileRef = inputFile == "-" ? fileManager.getSTDIN()
                                  : fileManager.getFileRef(inputFile, true);

  if (!fileRef) {
    reportError(llvm::errorToErrorCode(fileRef.takeError()));
    return nullptr;
  }

  ci.getSourceManager().createFileID(*fileRef, clang::SourceLocation(),
                                     clang::SrcMgr::C_User);

  auto fileBuffer = fileManager.getBufferForFile(*fileRef);

  if (!fileBuffer) {
    reportError(fileBuffer.getError());
    return nullptr;
  }

  auto sourceFile = std::make_shared<SourceFile>(inputFile);
  sourceFile->setMemoryBuffer(fileBuffer->get());
  sourceBuffers.push_back(std::move(*fileBuffer));
  return sourceFile;
}

EmitASTAction::EmitASTAction() : ASTAction(ASTActionKind::Parse) {}

void EmitASTAction::executeAction() {
  CompilerInstance &ci = getInstance();
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  // Get the default output stream, if none was specified.
  if (ci.isOutputStreamNull()) {
    if (!(os = ci.createDefaultOutputFile(
              false, ci.getSimulationOptions().modelName, "ast"))) {
      return;
    }
  }

  // Get the JSON object for the AST.
  llvm::json::Array files;

  if (baseModelicaAST) {
    files.push_back(baseModelicaAST->toJSON());
  }

  for (const auto &file : modelicaASTs) {
    files.push_back(file->toJSON());
  }

  // A single file is printed on its own, without an enclosing array.
  llvm::json::Value json = nullptr;

  if (files.size() == 1) {
    json = std::move(files.front());
  } else {
    json = std::move(files);
  }

  // Print the JSON object to file.
  if (ci.isOutputStreamNull()) {
    *os << llvm::formatv("{0:2}", json);
  } else {
    ci.getOutputStream() << llvm::formatv("{0:2}", json);
  }
}

void InitOnlyAction::executeAction() {
  CompilerInstance &ci = getInstance();
  auto &diag = ci.getDiagnostics();

  diag.Report(
      diag.getCustomDiagID(clang::DiagnosticsEngine::Warning,
                           "Use '--init-only' for testing purposes only"));

  auto &os = llvm::outs();

  const CodegenOptions &codegenOptions = ci.getCodeGenOptions();
  printCategory(os, "Code generation");
  printOption(os, "Time optimization level",
              static_cast<long>(codegenOptions.optLevel.getSpeedupLevel()));
  printOption(os, "Size optimization level",
              static_cast<long>(codegenOptions.optLevel.getSizeLevel()));
  printOption(os, "Debug information", codegenOptions.debug);
  printOption(os, "Assertions", codegenOptions.assertions);
  printOption(os, "Inlining", codegenOptions.inlining);
  printOption(os, "Runtime verification", codegenOptions.runtimeVerification);
  printOption(os, "Output arrays promotion",
              codegenOptions.outputArraysPromotion);
  printOption(os, "Read-only variables propagation",
              codegenOptions.readOnlyVariablesPropagation);
  printOption(os, "CSE", codegenOptions.cse);
  printOption(os, "OpenMP", codegenOptions.omp);
  os << "\n";

  const SimulationOptions &simulationOptions = ci.getSimulationOptions();
  printCategory(os, "Simulation");
  printOption(os, "Model", simulationOptions.modelName);
  printOption(os, "Solver", simulationOptions.solver);
  os << "\n";
}

void InitOnlyAction::printCategory(llvm::raw_ostream &os,
                                   llvm::StringRef category) const {
  os << "[" << category << "]\n";
}

void InitOnlyAction::printOption(llvm::raw_ostream &os, llvm::StringRef name,
                                 llvm::StringRef value) {
  os << " - " << name << ": " << value << "\n";
}

void InitOnlyAction::printOption(llvm::raw_ostream &os, llvm::StringRef name,
                                 bool value) {
  os << " - " << name << ": " << (value ? "true" : "false") << "\n";
}

void InitOnlyAction::printOption(llvm::raw_ostream &os, llvm::StringRef name,
                                 long value) {
  os << " - " << name << ": " << value << "\n";
}

void InitOnlyAction::printOption(llvm::raw_ostream &os, llvm::StringRef name,
                                 double value) {
  os << " - " << name << ": " << value << "\n";
}

CodeGenAction::CodeGenAction(CodeGenActionKind action)
    : ASTAction(ASTActionKind::Parse), action(action) {
  registerMLIRDialects();
  registerMLIRExtensions();
}

CodeGenAction::~CodeGenAction() {
  if (mlirModule != nullptr) {
    mlirModule->erase();
  }
}

bool CodeGenAction::beginSourceFilesAction() {
  if (!mlirContext) {
    createMLIRContext();
  }

  if (!setUpTargetMachine()) {
    return false;
  }

  if (action == CodeGenActionKind::GenerateMLIRModelica) {
    return generateMLIRModelica();
  }

  if (action == CodeGenActionKind::GenerateMLIRBaseModelica) {
    return generateMLIRBaseModelica();
  }

  if (action == CodeGenActionKind::GenerateMLIRLLVM) {
    return generateMLIRLLVM();
  }

  if (!llvmContext) {
    createLLVMContext();
  }

  assert(action == CodeGenActionKind::GenerateLLVMIR);
  return generateLLVMIR();
}

bool CodeGenAction::setUpTargetMachine() {
  CompilerInstance &ci = getInstance();
  const std::string &triple = ci.getTarget().getTriple().str();

  // Get the LLVM target.
  std::string targetError;

  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, targetError);

  if (!target) {
    // Print an error and exit if we couldn't find the requested target.
    // This generally occurs if we've forgotten to initialize the
    // TargetRegistry or if we have a bogus target triple.
    auto &diag = ci.getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                     "Invalid target triple '%0'"))
        << triple;

    return false;
  }

  // Create the LLVM TargetMachine.
  const CodegenOptions &codegenOptions = ci.getCodeGenOptions();

  llvm::CodeGenOptLevel optLevel = mapOptimizationLevelToCodeGenLevel(
      codegenOptions.optLevel, codegenOptions.debug);

  std::string cpu = ci.getCodeGenOptions().cpu;
  std::string features = llvm::join(ci.getCodeGenOptions().features, ",");

  auto relocationModel = std::optional<llvm::Reloc::Model>(llvm::Reloc::PIC_);

  targetMachine.reset(target->createTargetMachine(
      ci.getTarget().getTriple(), cpu, features, llvm::TargetOptions(),
      relocationModel, std::nullopt, optLevel));

  if (!targetMachine) {
    auto &diag = ci.getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                     "Can't create TargetMachine %0"))
        << triple;

    return false;
  }

  return true;
}

llvm::TargetMachine &CodeGenAction::getTargetMachine() {
  assert(targetMachine && "TargetMachine has not been initialized yet");
  return *targetMachine;
}

const llvm::TargetMachine &CodeGenAction::getTargetMachine() const {
  assert(targetMachine && "TargetMachine has not been initialized yet");
  return *targetMachine;
}

llvm::DataLayout CodeGenAction::getDataLayout() const {
  return getTargetMachine().createDataLayout();
}

void CodeGenAction::registerMLIRDialects() {
  // Register all the MLIR native dialects. This does not impact performance,
  // because of lazy loading.
  mlir::registerAllDialects(mlirDialectRegistry);

  // Register the custom dialects.
  mlirDialectRegistry
      .insert<mlir::modeling::ModelingDialect, mlir::modelica::ModelicaDialect,
              mlir::bmodelica::BaseModelicaDialect, mlir::ida::IDADialect,
              mlir::kinsol::KINSOLDialect, mlir::runtime::RuntimeDialect>();
}

void CodeGenAction::registerMLIRExtensions() {
  mlir::registerAllExtensions(mlirDialectRegistry);

  // Register the extensions of custom dialects.
  mlir::bmodelica::registerAllDialectInterfaceImplementations(
      mlirDialectRegistry);

  mlir::runtime::registerAllDialectInterfaceImplementations(
      mlirDialectRegistry);
}

void CodeGenAction::createMLIRContext() {
  CompilerInstance &ci = getInstance();

  mlirContext = std::make_unique<mlir::MLIRContext>(mlirDialectRegistry);
  mlirContext->enableMultithreading(ci.getFrontendOptions().multithreading);

  // Register the handler for the diagnostics.
  diagnosticHandler = std::make_unique<DiagnosticHandler>(ci);

  mlirContext->getDiagEngine().registerHandler(
      [&](mlir::Diagnostic &diag) -> mlir::LogicalResult {
        llvm::SmallVector<std::string> notes;

        for (const auto &note : diag.getNotes()) {
          notes.push_back(note.str());
        }

        return diagnosticHandler->emit(diag.getSeverity(), diag.getLocation(),
                                       diag.str(), notes);
      });

  // Load dialects.
  mlirContext->loadDialect<mlir::bmodelica::BaseModelicaDialect>();
  mlirContext->loadDialect<mlir::DLTIDialect>();
  mlirContext->loadDialect<mlir::LLVM::LLVMDialect>();
}

mlir::MLIRContext &CodeGenAction::getMLIRContext() {
  assert(mlirContext && "MLIR context has not been initialized");
  return *mlirContext;
}

void CodeGenAction::createLLVMContext() {
  llvmContext = std::make_unique<llvm::LLVMContext>();
}

llvm::LLVMContext &CodeGenAction::getLLVMContext() {
  assert(llvmContext && "LLVM context has not been initialized");
  return *llvmContext;
}

bool CodeGenAction::generateMLIR() {
  CompilerInstance &ci = getInstance();
  bool isMLIRInput =
      getCurrentInputs()[0].getKind().getLanguage() == Language::MLIR;

  // Unless set through -mmlir, the operations are printed within the notes of
  // the diagnostics only if the input is MLIR, as they would refer to an IR the
  // user has not written otherwise. The MLIR files can't be combined with other
  // files, so the kind of the first input applies to all of them.
  bool isPrintOpOnDiagnosticSet =
      llvm::any_of(ci.getFrontendOptions().mlirArgs, [](llvm::StringRef arg) {
        arg = arg.ltrim('-');
        return arg == "mlir-print-op-on-diagnostic" ||
               arg.starts_with("mlir-print-op-on-diagnostic=");
      });

  if (!isPrintOpOnDiagnosticSet) {
    getMLIRContext().printOpOnDiagnostic(isMLIRInput);
  }

  if (isMLIRInput) {
    // If the input is an MLIR file, parse it.
    if (getCurrentInputs().size() > 1) {
      auto &diags = ci.getDiagnostics();

      diags.Report(diags.getCustomDiagID(
          clang::DiagnosticsEngine::Fatal,
          "Invalid input: MLIR files can't be combined with other files"));

      return false;
    }

    llvm::SourceMgr sourceMgr;

    auto &fileManager = ci.getFileManager();
    auto inputFile = getCurrentInputs()[0].getFile();

    auto fileRef = inputFile == "-" ? fileManager.getSTDIN()
                                    : fileManager.getFileRef(inputFile, true);

    if (!fileRef) {
      auto &diags = ci.getDiagnostics();
      auto errorCode = llvm::errorToErrorCode(fileRef.takeError());

      if (inputFile != "-") {
        diags.Report(clang::diag::err_fe_error_reading)
            << inputFile << errorCode.message();
      } else {
        diags.Report(clang::diag::err_fe_error_reading_stdin)
            << errorCode.message();
      }

      return false;
    }

    ci.getSourceManager().createFileID(*fileRef, clang::SourceLocation(),
                                       clang::SrcMgr::C_User);

    auto fileBuffer = fileManager.getBufferForFile(*fileRef);

    if (!fileBuffer) {
      auto &diags = ci.getDiagnostics();
      auto errorCode = fileBuffer.getError();

      if (inputFile != "-") {
        diags.Report(clang::diag::err_fe_error_reading)
            << inputFile << errorCode.message();
      } else {
        diags.Report(clang::diag::err_fe_error_reading_stdin)
            << errorCode.message();
      }

      return false;
    }

    sourceMgr.AddNewSourceBuffer(std::move(*fileBuffer), llvm::SMLoc());

    // Parse the module.
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceFile<mlir::ModuleOp>(sourceMgr, &getMLIRContext());

    if (!module || mlir::failed(module->verifyInvariants())) {
      auto &diag = ci.getDiagnostics();

      diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                       "Could not parse MLIR"));

      return false;
    }

    mlirModule = std::make_unique<mlir::ModuleOp>(module.release());
  } else {
    // If the input is not an MLIR file, then the MLIR module will be
    // obtained starting from the AST.

    if (!ASTAction::beginSourceFilesAction()) {
      return false;
    }

    // Lower the Base Modelica file. The bridge also creates the module, which
    // is left empty if there is no such file.
    marco::import::bmodelica::Bridge bridge(getMLIRContext());

    if (baseModelicaAST && !bridge.lower(*baseModelicaAST)) {
      return false;
    }

    mlirModule = std::move(bridge.getMLIRModule());

    // Lower the classes of the Modelica files to the Modelica dialect.
    if (!modelicaASTs.empty()) {
      import::modelica::Bridge modelicaBridge(getMLIRContext());

      modelicaBridge.setLibraries(
          ci.getFrontendOptions().modelicaPaths,
          [this](llvm::StringRef file) { return loadLibraryFile(file); });

      for (const auto &file : modelicaASTs) {
        if (mlir::failed(modelicaBridge.addFile(*file))) {
          return false;
        }
      }

      if (mlir::failed(modelicaBridge.lower(
              *mlirModule, ci.getSimulationOptions().modelName))) {
        auto &diags = ci.getDiagnostics();

        diags.Report(diags.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                           "Lowering of the classes failed"));

        return false;
      }
    }
  }

  return finalizeMLIRModule();
}

bool CodeGenAction::finalizeMLIRModule() {
  CompilerInstance &ci = getInstance();

  // Set target triple and data layout inside the MLIR module.
  setMLIRModuleTargetTriple();
  setMLIRModuleDataLayout();

  // Verify the IR.
  mlir::PassManager pm(&getMLIRContext());
  pm.addPass(std::make_unique<VerifierPass>());

  if (!mlir::succeeded(pm.run(*mlirModule))) {
    auto &diag = ci.getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                     "Verification of MLIR code failed"));

    return false;
  }

  return true;
}

bool CodeGenAction::generateMLIRModelica() { return generateMLIR(); }

bool CodeGenAction::generateMLIRBaseModelica() {
  if (!generateMLIR()) {
    return false;
  }

  mlir::PassManager pm(&getMLIRContext());
  configureMLIRPassManager(pm);
  buildMLIRBaseModelicaGenerationPipeline(pm);

  return mlir::succeeded(pm.run(*mlirModule));
}

void CodeGenAction::buildMLIRBaseModelicaGenerationPipeline(
    mlir::PassManager &pm) {
  // The name of the model is ignored if all the sources are in Base Modelica.
  llvm::StringRef modelName;

  if (!modelicaASTs.empty()) {
    buildMLIRFlatteningPipeline(pm);
    pm.addPass(mlir::modelica::createEquationExpansionPass());
    pm.addPass(mlir::modelica::createConversionPreparationPass());
    pm.addPass(mlir::modelica::createIfEquationToExpressionPass());
    pm.addPass(mlir::createModelicaToBaseModelicaConversionPass());

    // Some errors of the user are detected only by the verifiers of the Base
    // Modelica operations. Run them explicitly, as the verification between the
    // passes is disabled in release builds.
    pm.addPass(std::make_unique<VerifierPass>());

    modelName = getInstance().getSimulationOptions().modelName;
  }

  pm.addPass(std::make_unique<SingleModelVerifierPass>(modelName));
}

bool CodeGenAction::generateMLIRLLVM() {
  if (!generateMLIR()) {
    return false;
  }

  mlir::PassManager pm(&getMLIRContext());
  configureMLIRPassManager(pm);
  CompilerInstance &ci = getInstance();

  auto onFailureFn = llvm::make_scope_exit([&] {
    if (ci.getFrontendOptions().printIROnFailure) {
      llvm::errs() << *mlirModule << "\n";
    }
  });

  // Build the pipeline.
  buildMLIRBaseModelicaGenerationPipeline(pm);

  buildMLIRModelCanonicalizationPipeline(pm);
  buildMLIRModelSolvingPipeline(pm);
  buildMLIRLoweringPipeline(pm);

  // Run the passes.
  if (mlir::failed(pm.run(*mlirModule))) {
    return false;
  }

  onFailureFn.release();
  return true;
}

void CodeGenAction::configureMLIRPassManager(mlir::PassManager &pm) {
  CompilerInstance &ci = getInstance();

  // Enable verification in case of a debug build.
#ifdef NDEBUG
  pm.enableVerifier(false);
#else
  pm.enableVerifier(true);
#endif

  // Apply the options received through -mmlir, if any. They are registered
  // only in that case. This does not alter the multithreading setting of the
  // context.
  if (!ci.getFrontendOptions().mlirArgs.empty() &&
      mlir::failed(mlir::applyPassManagerCLOptions(pm))) {
    auto &diags = ci.getDiagnostics();

    diags.Report(diags.getCustomDiagID(clang::DiagnosticsEngine::Error,
                                       "Invalid MLIR pass manager options"));
  }

  // If requested, print the statistics.
  if (ci.getFrontendOptions().printStatistics) {
    pm.enableTiming();
    pm.enableStatistics();
  }

  if (ci.getFrontendOptions().shouldPrintIR()) {
    // IR printing requires multithreading to be disabled.
    pm.getContext()->disableMultithreading();

    auto shouldPrintBeforePass = [&](mlir::Pass *pass,
                                     mlir::Operation *) -> bool {
      return pass->getArgument() == ci.getFrontendOptions().printIRBeforePass;
    };

    auto shouldPrintAfterPass = [&](mlir::Pass *pass,
                                    mlir::Operation *) -> bool {
      return pass->getArgument() == ci.getFrontendOptions().printIRAfterPass;
    };

    pm.enableIRPrinting(shouldPrintBeforePass, shouldPrintAfterPass, true,
                        false, false, llvm::errs());
  }
}

void CodeGenAction::setMLIRModuleTargetTriple() {
  assert(mlirModule && "MLIR module has not been created yet");
  const std::string &triple = getTargetMachine().getTargetTriple().str();

  llvm::StringRef tripleAttrName =
      mlir::LLVM::LLVMDialect::getTargetTripleAttrName();

  auto tripleAttr = mlir::StringAttr::get(mlirModule->getContext(), triple);

  auto existingTripleAttr =
      (*mlirModule)->getAttrOfType<mlir::StringAttr>(tripleAttrName);

  if (existingTripleAttr && existingTripleAttr != tripleAttr) {
    // The LLVM module already has a target triple which is different from
    // the one specified through the command-line.
    auto &diag = getInstance().getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Warning,
                                     "The target triple is being overridden"));
  }

  (*mlirModule)->setAttr(tripleAttrName, tripleAttr);
}

void CodeGenAction::setMLIRModuleDataLayout() {
  assert(mlirModule && "MLIR module has not been created yet");
  const llvm::DataLayout &dl = getTargetMachine().createDataLayout();

  llvm::StringRef dlAttrName = mlir::LLVM::LLVMDialect::getDataLayoutAttrName();

  auto dlAttr =
      mlir::StringAttr::get(&getMLIRContext(), dl.getStringRepresentation());

  auto existingDlAttr =
      (*mlirModule)->getAttrOfType<mlir::StringAttr>(dlAttrName);

  llvm::StringRef dlSpecAttrName = mlir::DLTIDialect::kDataLayoutAttrName;

  mlir::DataLayoutSpecInterface dlSpecAttr =
      mlir::translateDataLayout(dl, &getMLIRContext());

  dlSpecAttr = dlSpecAttr.combineWith(buildBaseModelicaDataLayoutSpec());

  auto existingDlSpecAttr =
      (*mlirModule)
          ->getAttrOfType<mlir::DataLayoutSpecInterface>(dlSpecAttrName);

  if ((existingDlAttr && existingDlAttr != dlAttr) ||
      (existingDlSpecAttr &&
       existingDlSpecAttr != mlir::cast<mlir::Attribute>(dlSpecAttr))) {
    // The MLIR module already has a data layout which is different from the
    // one given by the target machine.
    auto &diag = getInstance().getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Warning,
                                     "The data layout is being overridden"));
  }

  (*mlirModule)->setAttr(dlAttrName, dlAttr);

  (*mlirModule)
      ->setAttr(dlSpecAttrName, mlir::cast<mlir::Attribute>(dlSpecAttr));
}

namespace {
mlir::Attribute getTypeSizeAttr(mlir::MLIRContext *context,
                                uint64_t sizeInBits) {
  llvm::SmallVector<mlir::Attribute, 2> attrs;
  attrs.push_back(mlir::StringAttr::get(context, "size"));

  auto integerType = mlir::IntegerType::get(context, 64);
  attrs.push_back(mlir::IntegerAttr::get(integerType, sizeInBits));

  return mlir::ArrayAttr::get(context, attrs);
}
} // namespace

mlir::DataLayoutSpecInterface CodeGenAction::buildBaseModelicaDataLayoutSpec() {
  llvm::SmallVector<mlir::DataLayoutEntryInterface> entries;

  // Integer type.
  entries.push_back(mlir::DataLayoutEntryAttr::get(
      mlir::bmodelica::IntegerType::get(&getMLIRContext()),
      getTypeSizeAttr(&getMLIRContext(),
                      getInstance().getCodeGenOptions().bitWidth)));

  // Real type.
  entries.push_back(mlir::DataLayoutEntryAttr::get(
      mlir::bmodelica::RealType::get(&getMLIRContext()),
      getTypeSizeAttr(&getMLIRContext(),
                      getInstance().getCodeGenOptions().bitWidth)));

  return mlir::DataLayoutSpecAttr::get(&getMLIRContext(), entries);
}

void CodeGenAction::buildMLIRFlatteningPipeline(mlir::PassManager &pm) {
  pm.addPass(createMLIRInstantiationPass());
  pm.addPass(mlir::modelica::createConnectionExpansionPass());
  pm.addPass(mlir::modelica::createFlatteningPass());
}

void CodeGenAction::buildMLIRModelCanonicalizationPipeline(
    mlir::PassManager &pm) {
  CompilerInstance &ci = getInstance();

  if (!ci.getCodeGenOptions().debug) {
    // Remove the debug information if a non-debuggable executable has been
    // requested. By doing this at the beginning of the compilation pipeline
    // we reduce the time needed for the pass itself, as the code inevitably
    // grows while traversing the pipeline.
    pm.addPass(mlir::createStripDebugInfoPass());
  }

  // Try to simplify the starting IR.
  pm.addPass(createMLIRSimplificationPass());

  // Propagate the read-only variables and try to fold the constants right
  // after.
  pm.addPass(createMLIRReadOnlyVariablesPropagationPass());
  pm.addPass(createMLIRSimplificationPass());

  pm.addPass(mlir::bmodelica::createAutomaticDifferentiationPass());
  pm.addPass(mlir::bmodelica::createDerivativeChainRulePass());

  // Inline the pure functions marked as "inlinable" to possibly enable
  // simplifications for the model solving process.
  pm.addPass(mlir::bmodelica::createPureFunctionInliningPass());

  pm.addPass(mlir::bmodelica::createRecordInliningPass());
  pm.addPass(mlir::bmodelica::createFunctionUnwrapPass());
  pm.addPass(mlir::bmodelica::createFunctionManglingPass());
  pm.addPass(createMLIRSimplificationPass());

  // Infer the range boundaries for subscriptions.
  pm.addPass(mlir::bmodelica::createRangeBoundariesInferencePass());
  pm.addPass(createMLIRSimplificationPass());

  // Make the equations having only one element on its left and right-hand
  // sides.
  pm.addPass(mlir::bmodelica::createEquationSidesSplitPass());

  // Add additional inductions in case of equalities between arrays.
  pm.addPass(mlir::bmodelica::createEquationInductionsExplicitationPass());

  // Fold accesses operating on views.
  pm.addPass(mlir::bmodelica::createViewAccessFoldingPass());

  // Lift the equations.
  pm.addPass(mlir::bmodelica::createEquationTemplatesCreationPass());

  // Eliminate repeated function calls
  if (ci.getCodeGenOptions().functionCallsCSE) {
    pm.addPass(mlir::bmodelica::createCallCSEPass());
  }

  // Materialize the derivatives.
  pm.addPass(mlir::bmodelica::createDerivativesMaterializationPass());

  // Legalize the model.
  pm.addPass(mlir::bmodelica::createBindingEquationConversionPass());
  pm.addPass(mlir::bmodelica::createExplicitStartValueInsertionPass());
  pm.addPass(mlir::bmodelica::createModelAlgorithmConversionPass());

  auto lastPass =
      mlir::bmodelica::createExplicitInitialEquationsInsertionPass();

  if (!ci.getFrontendOptions().verificationModelPath.empty()) {
    pm.addInstrumentation(std::make_unique<VerificationModelEmitter>(
        lastPass.get(),
        ci.createOutputFile(ci.getFrontendOptions().verificationModelPath,
                            false)));
  }

  pm.addPass(std::move(lastPass));
}

void CodeGenAction::buildMLIRModelSolvingPipeline(mlir::PassManager &pm) {
  CompilerInstance &ci = getInstance();

  if (ci.getFrontendOptions().printModelInfo) {
    pm.addPass(mlir::bmodelica::createPrintModelInfoPass());
  }

  pm.addPass(createMLIRSimplificationPass());

  // Perform index reduction.
  pm.addPass(mlir::bmodelica::createPantelidesPass());

  // Handle the derivatives introduced while performing index reduction.
  pm.addPass(mlir::bmodelica::createDerivativesMaterializationPass());

  // Initialize the derivative variables. This can be done only after index
  // reduction, so not to pollute its analysis with dummy equations.
  pm.addPass(mlir::bmodelica::createDerivativesInitializationPass());

  pm.addPass(createMLIRMatchingPass());
  pm.addPass(mlir::bmodelica::createEquationAccessSplitPass());
  pm.addPass(mlir::bmodelica::createScalarRangesEquationSplitPass());

  if (ci.getCodeGenOptions().singleValuedInductionElimination) {
    pm.addPass(mlir::bmodelica::createSingleValuedInductionEliminationPass());
  }

  if (ci.getCodeGenOptions().variablesPruning) {
    pm.addPass(mlir::bmodelica::createVariablesPruningPass());
  }

  pm.addPass(mlir::bmodelica::createSCCDetectionPass());

  if (ci.getCodeGenOptions().variablesToParametersPromotion) {
    pm.addPass(mlir::bmodelica::createVariablesPromotionPass());
  }

  // Try to solve the cycles by substitution.
  pm.addPass(createMLIRSCCSolvingBySubstitutionPass());

  // Simplify the possibly complex accesses introduced by equations
  // substitutions.
  pm.addPass(createMLIRSimplificationPass());

  if (ci.getCodeGenOptions().singleValuedInductionElimination) {
    pm.addPass(mlir::bmodelica::createSingleValuedInductionEliminationPass());
  }

  // Apply the selected solver.
  pm.addPass(
      llvm::StringSwitch<std::unique_ptr<mlir::Pass>>(
          ci.getSimulationOptions().solver)
          .Case("euler-forward", createMLIREulerForwardPass())
          .Case("ida", createMLIRIDAPass())
          .Case("rk4", createMLIRRungeKuttaPass("rk4"))
          .Case("rk-euler-forward", createMLIRRungeKuttaPass("euler-forward"))
          .Case("rk-midpoint", createMLIRRungeKuttaPass("midpoint"))
          .Case("rk-heun", createMLIRRungeKuttaPass("heun"))
          .Case("rk-ralston", createMLIRRungeKuttaPass("ralston"))
          .Case("rk-heun-euler", createMLIRRungeKuttaPass("heun-euler"))
          .Case("rk-bogacki-shampine",
                createMLIRRungeKuttaPass("bogacki-shampine"))
          .Case("rk-fehlberg", createMLIRRungeKuttaPass("fehlberg"))
          .Case("rk-cash-karp", createMLIRRungeKuttaPass("cash-karp"))
          .Case("rk-dormand-prince", createMLIRRungeKuttaPass("dormand-prince"))
          .Case("rk-euler-backward", createMLIRRungeKuttaPass("euler-backward"))
          .Default(mlir::bmodelica::createEulerForwardPass()));

  // Solve the initial conditions model.
  pm.addPass(mlir::bmodelica::createInitialConditionsSolvingPass());

  // Schedule the equations.
  pm.addPass(mlir::bmodelica::createSchedulingPass());

  // Explicitate the equations.
  pm.addPass(mlir::bmodelica::createEquationExplicitationPass());

  // Export the unsolved SCCs to KINSOL.
  pm.addPass(createMLIRSCCSolvingWithKINSOLPass());

  // Check that no SCC is left unsolved.
  pm.addPass(mlir::bmodelica::createSCCAbsenceVerificationPass());
}

void CodeGenAction::buildMLIRLoweringPipeline(mlir::PassManager &pm) {
  CompilerInstance &ci = getInstance();

  // Parallelize the scheduled blocks.
  pm.addPass(mlir::bmodelica::createScheduleParallelizationPass());

  if (ci.getCodeGenOptions().equationsRuntimeScheduling) {
    // Delegate the calls to the equation functions to the runtime library.
    pm.addPass(mlir::bmodelica::createSchedulersInstantiationPass());
  }

  pm.addPass(createMLIRBaseModelicaToRuntimeConversionPass());

  pm.addPass(createMLIRFunctionScalarizationPass());

  // The calls must have all their arguments for the casts to be inserted.
  pm.addPass(mlir::bmodelica::createFunctionDefaultValuesConversionPass());
  pm.addPass(mlir::bmodelica::createExplicitCastInsertionPass());

  if (ci.getCodeGenOptions().runtimeVerification) {
    pm.addPass(mlir::createGenerateRuntimeVerificationPass());
  }

  if (ci.getCodeGenOptions().cse) {
    pm.addNestedPass<mlir::bmodelica::FunctionOp>(mlir::createCSEPass());
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createCSEPass());
  }

  pm.addPass(mlir::createBaseModelicaToCFConversionPass());

  if (ci.getCodeGenOptions().inlining) {
    pm.addPass(mlir::bmodelica::createInliningAttributeInsertionPass());
  }

  // Lower to MLIR core dialects.
  pm.addPass(mlir::createBaseModelicaToMLIRCoreConversionPass());
  pm.addPass(mlir::createSUNDIALSToFuncConversionPass());

  if (ci.getSimulationOptions().solver == "ida") {
    pm.addPass(mlir::createIDAToFuncConversionPass());
  }

  pm.addPass(mlir::createKINSOLToFuncConversionPass());
  pm.addPass(mlir::createRuntimeToFuncConversionPass());

  if (ci.getCodeGenOptions().optLevel != llvm::OptimizationLevel::O0) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createCanonicalizerPass());
  }

  // Recreate structured control flow whenever possible.
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createLiftControlFlowToSCFPass());

  // Generalize linalg operations.
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::createLinalgGeneralizeNamedOpsPass());

  // Perform bufferization.
  pm.addPass(createMLIROneShotBufferizePass());

  // Promote the output arrays to arguments.
  if (ci.getCodeGenOptions().outputArraysPromotion) {
    pm.addPass(mlir::bufferization::createBufferResultsToOutParamsPass());
  }

  // Lower the linalg dialect.
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::createConvertLinalgToAffineLoopsPass());

  // Optimize loops.
  if (ci.getCodeGenOptions().FuseLoops) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::affine::createLoopFusionPass());

    // Try to get rid of privatized memrefs that may have been introduced by
    // the loop fusion pass.
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::affine::createAffineScalarReplacementPass());
  }

  if (ci.getCodeGenOptions().loopTiling) {
    addMLIRLoopTilingPass(pm.nest<mlir::func::FuncOp>());
  }

  // Convert the calls to external functions. This is performed before the
  // insertion of deallocation instructions, because the conversion may
  // introduce temporary buffers to store the date in case of mismatch in
  // bitwidths. It is also performed before promoting buffers to stack, so that
  // the temporary allocations may also be promoted.
  pm.addPass(createMLIRBaseModelicaExternalCallsConversionPass());

  // Promote heap allocations to stack allocations.
  if (ci.getCodeGenOptions().heapToStackPromotion) {
    pm.addNestedPass<mlir::func::FuncOp>(createMLIRPromoteBuffersToStackPass());
  }

  // Buffer deallocations placements must be performed after loop
  // optimizations because they may introduce additional heap allocations.
  buildMLIRBufferDeallocationPipeline(pm);

  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::createConvertBufferizationToMemRefPass());

  // Convert the raw variables.
  // This must be performed only after the insertion of buffer deallocations,
  // so that the indirection level introduced by dynamically-sized
  // variables does not interfere.
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::createBaseModelicaRawVariablesConversionPass());

  if (ci.getCodeGenOptions().mem2reg) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createMem2Reg());
  }

  // Lower to LLVM dialect.
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::memref::createExpandStridedMetadataPass());

  // Move loop-independent code outside of loops.
  if (ci.getCodeGenOptions().loopHoisting) {
    pm.addNestedPass<mlir::func::FuncOp>(createAggressiveLICMPass());
  }

  pm.addNestedPass<mlir::func::FuncOp>(mlir::createLowerAffinePass());
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::createRuntimeModelMetadataConversionPass());

  // Perform again the conversion of bmodelica to core dialects,
  // as additional operations may have been introduced by the canonicalization
  // patterns.
  pm.addPass(mlir::createBaseModelicaToMLIRCoreConversionPass());

  pm.addPass(mlir::createAllToLLVMConversionPass());
  pm.addPass(mlir::createConvertToLLVMPass());

  // Finalization passes.
  pm.addPass(createHeapFunctionsReplacementPass());

  pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(
      mlir::createReconcileUnrealizedCastsPass());

  if (ci.getCodeGenOptions().optLevel != llvm::OptimizationLevel::O0) {
    pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(mlir::createCanonicalizerPass());
  }

  if (ci.getCodeGenOptions().debug) {
    // Attach debug information attributes.
    pm.addPass(mlir::LLVM::createDIScopeForLLVMFuncOpPass(
        {.emissionKind = mlir::LLVM::DIEmissionKind::Full}));
  }

  pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(
      mlir::LLVM::createLLVMLegalizeForExportPass());
}

std::unique_ptr<mlir::Pass> CodeGenAction::createMLIRInstantiationPass() {
  mlir::modelica::InstantiationPassOptions options;
  options.modelName = getInstance().getSimulationOptions().modelName;
  return mlir::modelica::createInstantiationPass(options);
}

std::unique_ptr<mlir::Pass> CodeGenAction::createMLIRSimplificationPass() {
  CompilerInstance &ci = getInstance();

  // The canonicalizer also simplifies the computations, so it is not used when
  // the optimizations are disabled.
  if (ci.getCodeGenOptions().optLevel == llvm::OptimizationLevel::O0) {
    return mlir::bmodelica::createNormalizationPass();
  }

  return mlir::createCanonicalizerPass();
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRReadOnlyVariablesPropagationPass() {
  CompilerInstance &ci = getInstance();
  mlir::bmodelica::ReadOnlyVariablesPropagationPassOptions options;

  // Without the full propagation, the subscripts depending on read-only
  // variables are propagated anyway, as they are needed to compute the
  // accesses of the equations.
  // TODO Remove once an interpreter can compute the values of the subscripts.
  options.subscriptsOnly = !ci.getCodeGenOptions().readOnlyVariablesPropagation;

  return mlir::bmodelica::createReadOnlyVariablesPropagationPass(options);
}

std::unique_ptr<mlir::Pass> CodeGenAction::createMLIRMatchingPass() {
  CompilerInstance &ci = getInstance();
  mlir::bmodelica::MatchingPassOptions options;

  options.enableScalarization =
      ci.getCodeGenOptions().matchingGraphScalarization;

  options.scalarAccessThreshold =
      ci.getCodeGenOptions().matchingGraphScalarizationThreshold;

  return mlir::bmodelica::createMatchingPass(options);
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRFunctionScalarizationPass() {
  CompilerInstance &ci = getInstance();

  mlir::bmodelica::FunctionScalarizationPassOptions options;
  options.assertions = ci.getCodeGenOptions().assertions;

  return mlir::bmodelica::createFunctionScalarizationPass(options);
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRRungeKuttaPass(llvm::StringRef variant) {
  mlir::bmodelica::RungeKuttaPassOptions options;
  options.variant = variant.str();

  return mlir::bmodelica::createRungeKuttaPass(options);
}

std::unique_ptr<mlir::Pass> CodeGenAction::createMLIREulerForwardPass() {
  auto &ci = getInstance();

  mlir::bmodelica::EulerForwardPassOptions options;

  options.rangedStateUpdateFunctions =
      ci.getCodeGenOptions().equationsRuntimeScheduling;

  return mlir::bmodelica::createEulerForwardPass(options);
}

std::unique_ptr<mlir::Pass> CodeGenAction::createMLIRIDAPass() {
  CompilerInstance &ci = getInstance();

  mlir::bmodelica::IDAPassOptions options;
  options.reducedSystem = ci.getSimulationOptions().IDAReducedSystem;
  options.reducedDerivatives = ci.getSimulationOptions().IDAReducedDerivatives;
  options.jacobianOneSweep = ci.getSimulationOptions().IDAJacobianOneSweep;
  options.debugInformation = ci.getCodeGenOptions().debug;

  return mlir::bmodelica::createIDAPass(options);
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRSCCSolvingBySubstitutionPass() {
  CompilerInstance &ci = getInstance();
  mlir::bmodelica::SCCSolvingBySubstitutionPassOptions options;

  options.maxIterations =
      ci.getCodeGenOptions().sccSolvingBySubstitutionMaxIterations;

  options.maxEquationsInSCC =
      ci.getCodeGenOptions().sccSolvingBySubstitutionMaxEquationsInSCC;

  return mlir::bmodelica::createSCCSolvingBySubstitutionPass(options);
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRSCCSolvingWithKINSOLPass() {
  CompilerInstance &ci = getInstance();

  mlir::bmodelica::SCCSolvingWithKINSOLPassOptions options;
  // TODO create options for KINSOL
  options.reducedDerivatives = ci.getSimulationOptions().IDAReducedDerivatives;
  options.jacobianOneSweep = ci.getSimulationOptions().IDAJacobianOneSweep;
  options.debugInformation = ci.getCodeGenOptions().debug;

  return mlir::bmodelica::createSCCSolvingWithKINSOLPass(options);
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRBaseModelicaToRuntimeConversionPass() {
  CompilerInstance &ci = getInstance();

  mlir::BaseModelicaToRuntimeConversionPassOptions options;
  options.variableFilter = ci.getFrontendOptions().variableFilter;

  return mlir::createBaseModelicaToRuntimeConversionPass(options);
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRBaseModelicaExternalCallsConversionPass() {
  CompilerInstance &ci = getInstance();

  mlir::BaseModelicaExternalCallsConversionPassOptions options;
  options.booleanBitWidth = ci.getTarget().getIntWidth();
  options.integerBitWidth = ci.getTarget().getIntWidth();
  options.indexBitWidth =
      ci.getTarget().getPointerWidth(clang::LangAS::Default);

  return mlir::createBaseModelicaExternalCallsConversionPass(options);
}

std::unique_ptr<mlir::Pass> CodeGenAction::createMLIROneShotBufferizePass() {
  mlir::bufferization::OneShotBufferizePassOptions options;
  options.bufferizeFunctionBoundaries = true;

  // Loops may yield newly allocated buffers, such as the ones iteratively
  // computing the power of a matrix.
  options.allowReturnAllocsFromLoops = true;

  return mlir::bufferization::createOneShotBufferizePass(options);
}

void CodeGenAction::buildMLIRBufferDeallocationPipeline(
    mlir::OpPassManager &pm) {
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::memref::createExpandReallocPass({.emitDeallocs = false}));

  pm.addPass(mlir::bufferization::createOwnershipBasedBufferDeallocationPass());

  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::bufferization::createBufferDeallocationSimplificationPass());

  // The general case needs a helper function, which can be created only when
  // operating on the module.
  pm.addPass(mlir::bufferization::createLowerDeallocationsPass());
}

void CodeGenAction::addMLIRLoopTilingPass(mlir::OpPassManager &pm) {
  const auto *subtargetInfo = getTargetMachine().getMCSubtargetInfo();

  if (auto cacheSize = subtargetInfo->getCacheSize(0);
      cacheSize && *cacheSize >= 1024) {

    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::affine::createLoopTilingPass(*cacheSize));
  }
}

std::unique_ptr<mlir::Pass>
CodeGenAction::createMLIRPromoteBuffersToStackPass() {
  // TODO: control with CLI
  unsigned int maxAllocSizeInBytes = 1024;

  auto isSmallAllocFn = [=](mlir::Value alloc) -> bool {
    auto type = mlir::dyn_cast<mlir::ShapedType>(alloc.getType());

    if (!type ||
        !alloc.getDefiningOp<mlir::bufferization::AllocationOpInterface>()) {
      return false;
    }

    if (!type.hasStaticShape()) {
      return false;
    }

    unsigned int bitwidth = mlir::DataLayout::closest(alloc.getDefiningOp())
                                .getTypeSizeInBits(type.getElementType());

    return type.getNumElements() * bitwidth <= maxAllocSizeInBytes * 8;
  };

  return mlir::bufferization::createPromoteBuffersToStackPass(isSmallAllocFn);
}

void CodeGenAction::registerMLIRToLLVMIRTranslations() {
  mlir::registerBuiltinDialectTranslation(getMLIRContext());
  mlir::registerLLVMDialectTranslation(getMLIRContext());
  mlir::registerOpenMPDialectTranslation(getMLIRContext());
}

bool CodeGenAction::generateLLVMIR() {
  CompilerInstance &ci = getInstance();

  if (getCurrentInputs()[0].getKind().getLanguage() == Language::LLVM_IR) {
    // If the input is an LLVM file, parse it return.
    if (getCurrentInputs().size() > 1) {
      auto &diags = ci.getDiagnostics();

      diags.Report(diags.getCustomDiagID(
          clang::DiagnosticsEngine::Fatal,
          "Invalid input: LLVM-IR files can't be combined with other files"));

      return false;
    }

    llvm::SMDiagnostic err;

    llvmModule = llvm::parseIRFile(getCurrentInputs()[0].getFile(), err,
                                   getLLVMContext());

    if (!llvmModule || llvm::verifyModule(*llvmModule, &llvm::errs())) {
      err.print("marco", llvm::errs());
      auto &diag = ci.getDiagnostics();

      diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                       "Could not parse LLVM-IR"));

      return false;
    }
  } else {
    // Obtain the LLVM dialect.
    if (!generateMLIRLLVM()) {
      return false;
    }

    // Register the MLIR translations to obtain LLVM-IR.
    registerMLIRToLLVMIRTranslations();

    // Translate to LLVM-IR.
    std::optional<llvm::StringRef> moduleName = mlirModule->getName();

    if (!moduleName) {
      // Fallback to the name of the compiled model.
      if (llvm::StringRef modelName = ci.getSimulationOptions().modelName;
          !modelName.empty()) {
        moduleName = modelName;
      }
    }

    llvmModule = mlir::translateModuleToLLVMIR(
        *mlirModule, getLLVMContext(),
        moduleName ? *moduleName : getCurrentInputs()[0].getFile());

    if (!llvmModule) {
      auto &diag = ci.getDiagnostics();

      diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Fatal,
                                       "Failed to create the LLVM module"));

      return false;
    }

    // Set the source file path inside the LLVM module.
    llvmModule->setSourceFileName(getCurrentInputs()[0].getFile());
  }

  // Set target triple and data layout inside the LLVM module.
  setLLVMModuleTargetTriple();
  setLLVMModuleDataLayout();

  return true;
}

void CodeGenAction::setLLVMModuleTargetTriple() {
  assert(llvmModule && "LLVM module has not been created yet");
  auto triple = getTargetMachine().getTargetTriple();

  if (llvmModule->getTargetTriple() != triple) {
    // The LLVM module already has a target triple which is different from
    // the one specified through the command-line.
    auto &diag = getInstance().getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Warning,
                                     "The target triple is being overridden"));
  }

  llvmModule->setTargetTriple(triple);
}

void CodeGenAction::setLLVMModuleDataLayout() {
  assert(llvmModule && "LLVM module has not been created yet");
  const llvm::DataLayout &dataLayout = getTargetMachine().createDataLayout();

  if (llvmModule->getDataLayout() != dataLayout) {
    // The LLVM module already has a data layout which is different from the
    // one given by the target machine.
    auto &diag = getInstance().getDiagnostics();

    diag.Report(diag.getCustomDiagID(clang::DiagnosticsEngine::Warning,
                                     "The data layout is being overridden"));
  }

  llvmModule->setDataLayout(dataLayout);
}

void CodeGenAction::runLLVMIRPipeline(
    clang::BackendAction backendAction,
    std::unique_ptr<llvm::raw_pwrite_stream> &os) {
  CompilerInstance &ci = getInstance();
  const auto &codeGenOptions = ci.getCodeGenOptions();
  auto &diags = ci.getDiagnostics();

  // Create the analysis managers.
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;

  // Create the pass manager builder.
  llvm::PassInstrumentationCallbacks pic;
  llvm::PipelineTuningOptions pto;
  std::optional<llvm::PGOOptions> pgoOpt;

  pto.LoopUnrolling = codeGenOptions.UnrollLoops;
  pto.LoopInterchange = codeGenOptions.InterchangeLoops;
  pto.LoopInterleaving = codeGenOptions.UnrollLoops;
  pto.LoopVectorization = codeGenOptions.VectorizeLoop;
  pto.SLPVectorization = codeGenOptions.VectorizeSLP;
  pto.MergeFunctions = codeGenOptions.MergeFunctions;
  pto.CallGraphProfile = !codeGenOptions.DisableIntegratedAS;
  pto.UnifiedLTO = codeGenOptions.UnifiedLTO;

  llvm::StandardInstrumentations si(llvmModule->getContext(),
                                    codeGenOptions.DebugPassManager);

  si.registerCallbacks(pic, &mam);

  llvm::PassBuilder pb(&getTargetMachine(), pto, pgoOpt, &pic);

  // Attempt to load pass plugins and register their callbacks with PB.
  for (auto &PluginFN : codeGenOptions.PassPlugins) {
    auto PassPlugin = llvm::PassPlugin::Load(PluginFN);

    if (PassPlugin) {
      PassPlugin->registerPassBuilderCallbacks(pb);
    } else {
      diags.Report(clang::diag::err_fe_unable_to_load_plugin)
          << PluginFN << toString(PassPlugin.takeError());
    }
  }

  for (const auto &PassCallback : codeGenOptions.PassBuilderCallbacks) {
    PassCallback(pb);
  }

#define HANDLE_EXTENSION(Ext)                                                  \
  get##Ext##PluginInfo().RegisterPassBuilderCallbacks(PB);
#include "llvm/Support/Extension.def"

  // Register the target library analysis directly and give it a customized
  // preset TLI.
  std::unique_ptr<llvm::TargetLibraryInfoImpl> tlii(llvm::driver::createTLII(
      llvmModule->getTargetTriple(), codeGenOptions.getVecLib()));

  fam.registerPass([&] { return llvm::TargetLibraryAnalysis(*tlii); });

  // Register all the basic analyses with the managers.
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  // Create the pass manager.
  llvm::ModulePassManager mpm;

  // Add a verifier pass, before any other passes, to catch CodeGen issues.
  if (codeGenOptions.VerifyModule) {
    mpm.addPass(llvm::VerifierPass());
  }

  if (codeGenOptions.PrepareForLTO) {
    mpm = pb.buildLTOPreLinkDefaultPipeline(codeGenOptions.optLevel);
  } else if (codeGenOptions.PrepareForThinLTO)
    mpm = pb.buildThinLTOPreLinkDefaultPipeline(codeGenOptions.optLevel);
  else {
    mpm = pb.buildPerModuleDefaultPipeline(codeGenOptions.optLevel);
  }

  if (backendAction == clang::BackendAction::Backend_EmitBC) {
    mpm.addPass(llvm::BitcodeWriterPass(*os));
  } else if (backendAction == clang::BackendAction::Backend_EmitLL) {
    mpm.addPass(llvm::PrintModulePass(*os));
  }

  // Run the passes.
  mpm.run(*llvmModule, mam);
}

void CodeGenAction::emitBackendOutput(clang::BackendAction backendAction,
                                      llvm::raw_pwrite_stream &os) {
  CompilerInstance &ci = getInstance();
  auto &diags = ci.getDiagnostics();

  assert(((backendAction == clang::BackendAction::Backend_EmitObj) ||
          (backendAction == clang::BackendAction::Backend_EmitAssembly)) &&
         "Unsupported action");

  // Setup the pass manager, i.e create an LLVM code-gen pass pipeline.
  // Currently only the legacy pass manager is supported.
  llvm::legacy::PassManager codeGenPasses;
  codeGenPasses.add(createTargetTransformInfoWrapperPass(
      getTargetMachine().getTargetIRAnalysis()));

  llvm::Triple triple(llvmModule->getTargetTriple());

  llvm::TargetLibraryInfoImpl *tlii =
      llvm::driver::createTLII(triple, ci.getCodeGenOptions().getVecLib());

  codeGenPasses.add(new llvm::TargetLibraryInfoWrapperPass(*tlii));

  llvm::CodeGenFileType fileType =
      (backendAction == clang::BackendAction::Backend_EmitAssembly)
          ? llvm::CodeGenFileType::AssemblyFile
          : llvm::CodeGenFileType::ObjectFile;

  if (getTargetMachine().addPassesToEmitFile(codeGenPasses, os, nullptr,
                                             fileType)) {
    unsigned diagID =
        diags.getCustomDiagID(clang::DiagnosticsEngine::Error,
                              "emission of this file type is not supported");

    diags.Report(diagID);
    delete tlii;
    return;
  }

  // Run the passes.
  codeGenPasses.run(*llvmModule);

  // Cleanup.
  delete tlii;
}

EmitMLIRModelicaAction::EmitMLIRModelicaAction()
    : CodeGenAction(CodeGenActionKind::GenerateMLIRModelica) {}

void EmitMLIRModelicaAction::executeAction() {
  CompilerInstance &ci = getInstance();
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  // Get the default output stream, if none was specified.
  if (ci.isOutputStreamNull()) {
    auto fileOrBufferNames = getCurrentFilesOrBufferNames();

    if (!(os = ci.createDefaultOutputFile(
              false, ci.getSimulationOptions().modelName, "mo.mlir"))) {
      return;
    }
  }

  // Emit MLIR.
  mlirModule->print(ci.isOutputStreamNull() ? *os : ci.getOutputStream());
}

EmitMLIRBaseModelicaAction::EmitMLIRBaseModelicaAction()
    : CodeGenAction(CodeGenActionKind::GenerateMLIRBaseModelica) {}

void EmitMLIRBaseModelicaAction::executeAction() {
  CompilerInstance &ci = getInstance();
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  // Get the default output stream, if none was specified.
  if (ci.isOutputStreamNull()) {
    if (!(os = ci.createDefaultOutputFile(
              false, ci.getSimulationOptions().modelName, "bmo.mlir"))) {
      return;
    }
  }

  // Emit MLIR.
  mlirModule->print(ci.isOutputStreamNull() ? *os : ci.getOutputStream());
}

EmitMLIRLLVMAction::EmitMLIRLLVMAction()
    : CodeGenAction(CodeGenActionKind::GenerateMLIRLLVM) {}

void EmitMLIRLLVMAction::executeAction() {
  CompilerInstance &ci = getInstance();
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  // Get the default output stream, if none was specified.
  if (ci.isOutputStreamNull()) {
    auto fileOrBufferNames = getCurrentFilesOrBufferNames();

    if (!(os = ci.createDefaultOutputFile(
              false, ci.getSimulationOptions().modelName, "llvm.mlir"))) {
      return;
    }
  }

  // Emit MLIR.
  mlirModule->print(ci.isOutputStreamNull() ? *os : ci.getOutputStream());
}

EmitLLVMIRAction::EmitLLVMIRAction()
    : CodeGenAction(CodeGenActionKind::GenerateLLVMIR) {}

void EmitLLVMIRAction::executeAction() {
  CompilerInstance &ci = getInstance();

  // Get the default output stream, if none was specified.
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  if (ci.isOutputStreamNull()) {
    if (!(os = ci.createDefaultOutputFile(
              false, ci.getSimulationOptions().modelName, "ll"))) {
      return;
    }
  } else {
    os = ci.takeOutputStream();
  }

  // Emit LLVM-IR.
  runLLVMIRPipeline(clang::BackendAction::Backend_EmitLL, os);
}

EmitBitcodeAction::EmitBitcodeAction()
    : CodeGenAction(CodeGenActionKind::GenerateLLVMIR) {}

void EmitBitcodeAction::executeAction() {
  CompilerInstance &ci = getInstance();

  // Get the default output stream, if none was specified.
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  if (ci.isOutputStreamNull()) {
    if (!(os = ci.createDefaultOutputFile(
              true, ci.getSimulationOptions().modelName, "bc"))) {
      return;
    }
  } else {
    os = ci.takeOutputStream();
  }

  // Emit the bitcode.
  runLLVMIRPipeline(clang::BackendAction::Backend_EmitBC, os);
}

EmitAssemblyAction::EmitAssemblyAction()
    : CodeGenAction(CodeGenActionKind::GenerateLLVMIR) {}

void EmitAssemblyAction::executeAction() {
  CompilerInstance &ci = getInstance();

  // Get the default output stream, if none was specified.
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  if (ci.isOutputStreamNull()) {
    if (!(os = ci.createDefaultOutputFile(
              false, ci.getSimulationOptions().modelName, "s"))) {
      return;
    }
  } else {
    os = ci.takeOutputStream();
  }

  // Emit the assembly code.
  runLLVMIRPipeline(clang::BackendAction::Backend_EmitAssembly, os);
  emitBackendOutput(clang::BackendAction::Backend_EmitAssembly, *os);
}

EmitObjAction::EmitObjAction()
    : CodeGenAction(CodeGenActionKind::GenerateLLVMIR) {}

void EmitObjAction::executeAction() {
  CompilerInstance &ci = getInstance();

  // Get the default output stream, if none was specified.
  std::unique_ptr<llvm::raw_pwrite_stream> os;

  if (ci.isOutputStreamNull()) {
    if (!(os = ci.createDefaultOutputFile(
              true, ci.getSimulationOptions().modelName, "o"))) {
      return;
    }
  } else {
    os = ci.takeOutputStream();
  }

  // Emit the object file.
  runLLVMIRPipeline(clang::BackendAction::Backend_EmitObj, os);
  emitBackendOutput(clang::BackendAction::Backend_EmitObj, *os);
}
} // namespace marco::frontend
